import re


class ToolRetriever:

    PROFILES = {
        "autorig": {
            "priority": 100,
            "triggers": [
                "自动绑骨", "自动绑定骨骼", "骨骼绑定",
                "角色绑骨", "psd绑骨", "autorig",
                "rigging", "自动骨骼",
            ],
            "primary": ["detect_parts", "autorig"],
            "support": [
                "inspect_project", "describe_rig",
                "validate_project",
            ],
        },
        "mesh": {
            "priority": 90,
            "triggers": [
                "网格权重", "自动权重", "平滑权重",
                "网格", "蒙皮", "顶点权重",
                "make mesh", "auto weight", "skinning",
            ],
            "primary": [
                "make_mesh", "auto_weight",
                "set_weights", "smooth_weights",
            ],
            "support": [
                "inspect_project", "describe_rig",
                "validate_project",
            ],
        },
        "scene": {
            "priority": 110,
            "triggers": [
                "多角色场景", "角色场景", "场景制作",
                "场景", "演员", "镜头", "舞台",
                "scene", "actor", "multiple characters",
            ],
            "primary": [
                "add_actor", "add_clip", "set_actor",
                "remove_clip", "set_layer_depth",
            ],
            "support": ["inspect_project", "validate_project"],
        },
        "animation": {
            "priority": 80,
            "triggers": [
                "骨骼动画", "关键帧动画",
                "动画制作", "制作动画", "关键帧",
                "动画", "animation", "keyframe", "motion",
            ],
            "primary": [
                "add_animation", "set_bone_key",
                "delete_bone_key", "describe_animation",
                "sample_pose",
            ],
            "support": [
                "inspect_project", "describe_rig",
                "validate_project", "lint_animations",
            ],
        },
        "audio": {
            "priority": 95,
            "triggers": [
                "口型同步", "唇形同步",
                "配音音频", "音频同步",
                "音频", "口型", "配音",
                "lip sync", "audio",
            ],
            "primary": [
                "add_audio_track", "set_audio_track",
                "lip_sync", "remove_audio_track",
            ],
            "support": ["inspect_project", "validate_project"],
        },
        "physics": {
            "priority": 85,
            "triggers": [
                "头发物理", "布料物理",
                "物理烘焙", "物理模拟",
                "物理", "physics", "bake physics",
            ],
            "primary": [
                "add_constraint", "set_constraint",
                "set_constraint_key", "bake_physics",
            ],
            "support": [
                "inspect_project", "describe_rig",
                "validate_project",
            ],
        },
    }

    ALIASES = {
        "psd": ["psd"],
        "拆图": ["layer", "parts"],
        "识别部位": ["detect_parts"],
        "骨骼": ["bone", "skeleton"],
        "绑骨": ["autorig"],
        "网格": ["mesh"],
        "权重": ["weight", "weights"],
        "顶点": ["vertex", "vertices"],
        "动画": ["animation"],
        "关键帧": ["key"],
        "场景": ["scene"],
        "演员": ["actor"],
        "镜头": ["clip", "shot"],
        "音频": ["audio"],
        "口型": ["lip_sync"],
        "物理": ["physics"],
        "头发": ["hair"],
        "检查": ["inspect", "validate"],
        "验证": ["validate"],
        "姿势": ["pose"],
        "表情": ["expression"],
    }

    def __init__(self, default_top_k=8, min_score=20):
        self.default_top_k = default_top_k
        self.min_score = min_score

    @staticmethod
    def _tokens(text):
        return re.findall(
            r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+",
            text.lower(),
        )

    def _expand_query(self, task):
        terms = set(self._tokens(task))

        for chinese, aliases in self.ALIASES.items():
            if chinese in task:
                terms.update(aliases)

        return terms

    def _matched_profiles(self, task):
        task_lower = task.lower()
        matches = []

        for name, profile in self.PROFILES.items():
            if any(
                trigger.lower() in task_lower
                for trigger in profile["triggers"]
            ):
                matches.append(name)

        if "scene" in matches:
            matches = ["scene"]
        elif "autorig" in matches:
            matches = ["autorig"]
        elif "audio" in matches:
            matches = ["audio"]

        return matches

    @staticmethod
    def _tool_text(tool):
        return " ".join([
            tool.get("name", ""),
            tool.get("description", ""),
        ]).lower()

    def retrieve(self, task, tools, top_k=None):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("任务描述不能为空")

        if not isinstance(tools, (list, tuple)):
            raise TypeError("tools 必须是工具列表")

        if top_k is None:
            top_k = self.default_top_k

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k 必须是正整数")

        profiles = self._matched_profiles(task)
        terms = self._expand_query(task)

        profile_scores = {}

        for profile_name in profiles:
            profile = self.PROFILES[profile_name]

            for name in profile["primary"]:
                profile_scores[name] = max(
                    profile_scores.get(name, 0), 100
                )

            for name in profile["support"]:
                profile_scores[name] = max(
                    profile_scores.get(name, 0), 45
                )

        results = []

        for tool in tools:
            name = tool.get("name", "")
            description = tool.get("description", "")
            score = profile_scores.get(name, 0)
            matched_terms = []

            for term in terms:
                if term in name.lower():
                    score += 12
                    matched_terms.append(term)
                elif term in description.lower():
                    score += 3
                    matched_terms.append(term)

            if score < self.min_score:
                continue

            results.append({
                "name": name,
                "description": description,
                "inputSchema": tool.get("inputSchema", {}),
                "score": score,
                "matchedTerms": sorted(set(matched_terms)),
                "profiles": profiles,
                "source": (
                    "profile" if name in profile_scores else "text"
                ),
            })

        results.sort(
            key=lambda item: (-item["score"], item["name"])
        )

        selected = results[:top_k]

        return {
            "task": task,
            "matchedProfiles": profiles,
            "totalAvailable": len(tools),
            "totalMatched": len(results),
            "selectedCount": len(selected),
            "selected": selected,
        }

    def retrieve_from_runtime(self, task, runtime, top_k=None):
        return self.retrieve(task, runtime.list_tools(), top_k)
