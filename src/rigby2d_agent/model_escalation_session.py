from __future__ import annotations

import asyncio
import inspect
import threading
import uuid
from typing import Callable

from rigby2d_agent.model_escalation import (
    ModelEscalationEvent,
    ModelEscalationRequest,
)
from rigby2d_agent.model_tier_coordinator import (
    ModelTier,
    ModelTierCoordinator,
    ModelUsagePolicy,
)


class ModelEscalationSession:
    """Task-scoped model session with explicit semantic escalation.

    The session snapshots the coordinator policy at creation time.
    It never accesses model endpoints directly. Model calls and cloud
    continuation are delegated to controlled coordinator methods.
    """

    def __init__(
        self,
        coordinator: ModelTierCoordinator,
        *,
        policy_snapshot: ModelUsagePolicy,
        event_callback: Callable[[ModelEscalationEvent], None] | None = None,
    ) -> None:
        if not isinstance(coordinator, ModelTierCoordinator):
            raise TypeError("coordinator must be a ModelTierCoordinator.")

        if not isinstance(policy_snapshot, ModelUsagePolicy):
            raise TypeError("policy_snapshot must be a ModelUsagePolicy.")

        if event_callback is not None and not callable(event_callback):
            raise TypeError("event_callback must be callable or None.")

        if event_callback is not None and (
            inspect.iscoroutinefunction(event_callback)
            or inspect.iscoroutinefunction(
                getattr(event_callback, "__call__", None)
            )
        ):
            raise TypeError("event_callback must be synchronous.")

        self._coordinator = coordinator
        self._policy_snapshot = policy_snapshot
        self._event_callback = event_callback
        self._state_lock = threading.RLock()
        self._request_lock = asyncio.Lock()
        self._last_successful_tier: ModelTier | None = None
        self._escalated = False
        self._restored_request: ModelEscalationRequest | None = None

    @property
    def policy_snapshot(self) -> ModelUsagePolicy:
        return self._policy_snapshot

    @property
    def escalated(self) -> bool:
        with self._state_lock:
            return self._escalated

    def _emit(self, event: ModelEscalationEvent) -> None:
        callback = self._event_callback
        if callback is None:
            return

        try:
            result = callback(event)
            if inspect.isawaitable(result):
                close = getattr(result, "close", None)
                if callable(close):
                    close()
                raise TypeError(
                    "event_callback must be synchronous and return None."
                )
        except Exception:
            # Audit failures must never alter model execution.
            return

    async def complete(self, request):
        """Complete one request using this session's policy snapshot."""
        async with self._request_lock:
            with self._state_lock:
                self._last_successful_tier = None
                escalated = self._escalated

            def observe_tier(event) -> None:
                with self._state_lock:
                    if event.outcome == "success":
                        self._last_successful_tier = event.tier
                    else:
                        self._last_successful_tier = None

            return await self._coordinator._complete_session_request(
                request,
                policy_snapshot=self._policy_snapshot,
                escalated=escalated,
                event_observer=observe_tier,
            )

    @property
    def restored_request(self) -> ModelEscalationRequest | None:
        with self._state_lock:
            return self._restored_request

    def _validate_restore_unlocked(self) -> None:
        if self._escalated:
            raise RuntimeError("Session has already been escalated.")
        if self._policy_snapshot is not ModelUsagePolicy.AUTO:
            raise RuntimeError(
                "Persisted escalation recovery requires AUTO policy."
            )
        endpoint = self._coordinator.cloud_endpoint
        if endpoint is None or not endpoint.enabled:
            raise RuntimeError(
                "Persisted escalation recovery requires an enabled cloud endpoint."
            )

    def validate_escalation_restore(self) -> bool:
        """Check restore eligibility without changing session state."""
        with self._state_lock:
            self._validate_restore_unlocked()
        return True

    def restore_escalation(
        self,
        request: ModelEscalationRequest,
        *,
        phase: str,
        task_id: str | None = None,
        request_id: str | None = None,
    ) -> bool:
        """Restore an accepted handoff into a newly created session.

        This does not replay a local request or invoke a model endpoint.
        """
        if not isinstance(request, ModelEscalationRequest):
            raise TypeError("request must be a ModelEscalationRequest.")

        event_id = request_id if request_id is not None else uuid.uuid4().hex

        # Validate event metadata before mutating the session.
        requested_event = ModelEscalationEvent(
            request_id=event_id,
            task_id=task_id,
            phase=phase,
            outcome="requested",
            reason_code="persisted_handoff_recovery",
        )
        accepted_event = ModelEscalationEvent(
            request_id=event_id,
            task_id=task_id,
            phase=phase,
            outcome="accepted",
            reason_code="persisted_handoff_recovery",
        )

        with self._state_lock:
            self._validate_restore_unlocked()
            self._restored_request = request
            self._escalated = True

        self._emit(requested_event)
        self._emit(accepted_event)
        return True

    def request_escalation(
        self,
        request: ModelEscalationRequest,
        *,
        phase: str,
        task_id: str | None = None,
        request_id: str | None = None,
        before_accept: Callable[[ModelEscalationRequest, str], None] | None = None,
    ) -> bool:
        """Accept at most one local-to-cloud semantic escalation.

        Returns True only when the next request in this session will
        continue on the cloud tier.
        """
        if not isinstance(request, ModelEscalationRequest):
            raise TypeError(
                "request must be a ModelEscalationRequest."
            )

        if before_accept is not None and not callable(before_accept):
            raise TypeError("before_accept must be callable or None.")
        if before_accept is not None and (
            inspect.iscoroutinefunction(before_accept)
            or inspect.iscoroutinefunction(getattr(before_accept, "__call__", None))
        ):
            raise TypeError("before_accept must be synchronous.")
        event_id = request_id if request_id is not None else uuid.uuid4().hex

        # Construct first so phase, request_id and task_id are validated
        # before any state transition occurs.
        self._emit(
            ModelEscalationEvent(
                request_id=event_id,
                task_id=task_id,
                phase=phase,
                outcome="requested",
                reason_code="model_requested_escalation",
            )
        )

        with self._state_lock:
            rejection_code = None

            if self._escalated:
                rejection_code = "already_escalated"
            elif self._policy_snapshot is ModelUsagePolicy.LOCAL_ONLY:
                rejection_code = "local_only_policy"
            elif self._policy_snapshot is ModelUsagePolicy.CLOUD_ONLY:
                rejection_code = "cloud_only_policy"
            elif self._last_successful_tier is ModelTier.CLOUD:
                rejection_code = "already_on_cloud"
            elif self._last_successful_tier is not ModelTier.LOCAL:
                rejection_code = "no_successful_local_response"
            else:
                endpoint = self._coordinator.cloud_endpoint
                if endpoint is None or not endpoint.enabled:
                    rejection_code = "cloud_unavailable"

            accepted = rejection_code is None
            if accepted:
                if before_accept is not None:
                    before_accept(request, phase)
                self._escalated = True

        self._emit(
            ModelEscalationEvent(
                request_id=event_id,
                task_id=task_id,
                phase=phase,
                outcome="accepted" if accepted else "rejected",
                reason_code=(
                    "local_capability_insufficient"
                    if accepted
                    else rejection_code
                ),
            )
        )

        return accepted
