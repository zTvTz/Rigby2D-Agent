import re


class ToolRetriever:

    PROFILES = {
        "inspection": {
            "priority": 120,
            "keywords": [
                "inspect", "inspection", "examine", "review",
                "audit", "scan", "analyze", "analyse",
                "inventory", "summarize", "summary",
                "project structure", "directory structure",
                "hierarchy", "attachments", "slots",
                "validate", "validation", "lint",
                "\u68c0\u67e5", "\u67e5\u770b",
                "\u5ba1\u67e5", "\u5206\u6790",
                "\u626b\u63cf", "\u76d8\u70b9",
                "\u7ed3\u6784", "\u9a8c\u8bc1",
                "\u68c0\u7d22",
            ],
            "primary": [
                "inspect_project", "describe_rig",
                "describe_animation", "sample_pose",
                "validate_project", "lint_animations",
                "lint_state_machines", "detect_parts",
                "map_bones", "world_to_local",
            ],
            "support": [],
        },
        "autorig": {
            "priority": 100,
            "keywords": [
                "自动绑骨", "自动绑定骨骼", "骨骼绑定",
                "角色绑骨", "自动骨骼", "绑定骨骼",
                "autorig", "auto rig", "auto-rig",
                "rigging", "automatically rig",
                "automatically bind", "rig its skeleton",
                "rig the skeleton", "character rig",
                "bone binding", "skeleton binding",
                "bind bones", "rig a character",
            ],
            "primary": ["detect_parts", "autorig"],
            "support": [
                "inspect_project", "describe_rig",
                "validate_project",
            ],
        },
        "mesh": {
            "priority": 90,
            "keywords": [
                "网格权重", "自动权重", "平滑权重",
                "网格", "蒙皮", "顶点权重",
                "蒙皮权重", "网格变形",
                "mesh", "meshes", "make mesh",
                "skinning", "skin weights",
                "optimize skin weights",
                "vertex weights", "weight painting",
                "auto weight", "mesh weights",
                "weight optimization",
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
            "keywords": [
                "多角色场景", "角色场景", "场景制作",
                "场景", "演员", "镜头", "舞台",
                "scene", "actor", "actors",
                "multiple characters", "multi-character",
                "multi character", "stage",
                "shot", "shots", "scene performance",
            ],
            "primary": [
                "add_actor", "add_clip", "set_actor",
                "remove_clip", "set_layer_depth",
            ],
            "support": ["inspect_project", "validate_project"],
        },
        "animation": {
            "priority": 80,
            "keywords": [
                "骨骼动画", "关键帧动画",
                "动画制作", "制作动画", "关键帧",
                "动画", "animation", "animations",
                "keyframe", "keyframes",
                "skeletal animation", "bone animation",
                "motion", "animate", "animating",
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
            "keywords": [
                "口型同步", "唇形同步",
                "配音音频", "音频同步",
                "音频", "口型", "配音",
                "lip sync", "lip-sync",
                "audio", "voice", "speech audio",
                "voice acting", "mouth animation",
                "mouth sync", "phoneme",
            ],
            "primary": [
                "add_audio_track", "set_audio_track",
                "lip_sync", "remove_audio_track",
            ],
            "support": ["inspect_project", "validate_project"],
        },
        "physics": {
            "priority": 85,
            "keywords": [
                "头发物理", "布料物理",
                "物理烘焙", "物理模拟",
                "物理", "physics", "bake physics",
                "hair physics", "cloth physics",
                "spring physics", "simulation",
                "physical simulation",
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

    for _profile in PROFILES.values():
        _profile["triggers"] = _profile["keywords"]

    ALIASES = {
        "\u68c0\u67e5": ["inspect", "validate", "review"],
        "\u67e5\u770b": ["inspect", "describe"],
        "\u5206\u6790": ["analyze", "inspect"],
        "\u626b\u63cf": ["scan", "inspect"],
        "\u9a8c\u8bc1": ["validate", "lint"],
        "psd": ["psd"],
        "拆图": ["layer", "parts"],
        "识别部位": ["detect_parts"],
        "骨骼": ["bone", "skeleton"],
        "绑骨": ["autorig", "rigging"],
        "网格": ["mesh"],
        "权重": ["weight", "weights"],
        "蒙皮": ["skinning", "skin"],
        "顶点": ["vertex", "vertices"],
        "动画": ["animation"],
        "关键帧": ["key", "keyframe"],
        "场景": ["scene"],
        "演员": ["actor"],
        "镜头": ["clip", "shot"],
        "音频": ["audio"],
        "口型": ["lip_sync"],
        "物理": ["physics"],
        "头发": ["hair"],
        "布料": ["cloth"],
        "检查": ["inspect", "validate"],
        "验证": ["validate"],
        "姿势": ["pose"],
        "表情": ["expression"],
    }

    STOPWORDS = {
        "a", "an", "the", "and", "or", "to", "of", "for",
        "with", "its", "their", "this", "that", "in", "on",
        "create", "make", "build", "please", "using",
        "为", "给", "把", "并", "和", "以及", "进行",
        "制作", "创建", "角色",
    }

    def __init__(self, default_top_k=8, min_score=20):
        if not isinstance(default_top_k, int) or isinstance(default_top_k, bool) or default_top_k < 1:
            raise ValueError("default_top_k 必须是正整数")

        if not isinstance(min_score, int) or isinstance(min_score, bool) or min_score < 0:
            raise ValueError("min_score 必须是非负整数")

        self.default_top_k = default_top_k
        self.min_score = min_score

    @staticmethod
    def _tokens(text):
        return re.findall(
            r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+",
            text.lower(),
        )

    @staticmethod
    def _keyword_matches(task, keyword):
        task_lower = task.lower()
        keyword_lower = keyword.lower()

        if re.search(r"[\u4e00-\u9fff]", keyword_lower):
            return keyword_lower in task_lower

        pattern = (
            r"(?<![a-z0-9_])"
            + re.escape(keyword_lower)
            + r"(?![a-z0-9_])"
        )

        return re.search(pattern, task_lower) is not None

    def _expand_query(self, task):
        terms = {
            token for token in self._tokens(task)
            if token not in self.STOPWORDS and len(token) > 1
        }

        for chinese, aliases in self.ALIASES.items():
            if chinese in task:
                terms.update(aliases)

        return terms

    def _matched_profiles(self, task):
        matches = []

        for name, profile in self.PROFILES.items():
            if any(
                self._keyword_matches(task, keyword)
                for keyword in profile["keywords"]
            ):
                matches.append(name)

        return sorted(
            matches,
            key=lambda name: (
                -self.PROFILES[name]["priority"],
                name,
            ),
        )

    @staticmethod
    def _tool_text(tool):
        return " ".join([
            str(tool.get("name", "")),
            str(tool.get("description", "")),
        ]).lower()

    @staticmethod
    def _term_matches(term, text):
        if re.search(r"[\u4e00-\u9fff]", term):
            return term in text

        pattern = (
            r"(?<![a-z0-9_])"
            + re.escape(term.lower())
            + r"(?![a-z0-9_])"
        )

        return re.search(pattern, text) is not None

    def retrieve(self, task, tools, top_k=None):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("任务描述不能为空")

        if not isinstance(tools, (list, tuple)):
            raise TypeError("tools 必须是工具列表")

        if top_k is None:
            top_k = self.default_top_k

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k 必须是正整数")

        profiles = self._matched_profiles(task)
        terms = self._expand_query(task)

        profile_scores = {}
        tool_profiles = {}

        for profile_name in profiles:
            profile = self.PROFILES[profile_name]

            for name in profile["primary"]:
                profile_scores[name] = max(
                    profile_scores.get(name, 0),
                    100 + profile["priority"] // 20,
                )
                tool_profiles.setdefault(name, set()).add(profile_name)

            for name in profile["support"]:
                profile_scores[name] = max(
                    profile_scores.get(name, 0),
                    45 + profile["priority"] // 20,
                )
                tool_profiles.setdefault(name, set()).add(profile_name)

        results = []
        seen_names = set()

        for tool in tools:
            if not isinstance(tool, dict):
                continue

            name = tool.get("name", "")

            if not isinstance(name, str) or not name:
                continue

            if name in seen_names:
                continue

            seen_names.add(name)

            description = tool.get("description", "")

            if not isinstance(description, str):
                description = str(description)

            name_lower = name.lower()
            description_lower = description.lower()

            score = profile_scores.get(name, 0)
            matched_terms = []

            for term in terms:
                if self._term_matches(term, name_lower):
                    score += 12
                    matched_terms.append(term)
                elif self._term_matches(term, description_lower):
                    score += 3
                    matched_terms.append(term)

            if score < self.min_score:
                continue

            related_profiles = sorted(
                tool_profiles.get(name, set()),
                key=lambda item: (
                    -self.PROFILES[item]["priority"],
                    item,
                ),
            )

            results.append({
                "name": name,
                "description": description,
                "inputSchema": tool.get("inputSchema", {}),
                "annotations": tool.get("annotations"),
                "score": score,
                "matchedTerms": sorted(set(matched_terms)),
                "profiles": related_profiles,
                "source": "profile" if related_profiles else "text",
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