import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

DEFAULT_SKILLS_DIR = Path(__file__).resolve().parents[2] / "skills"


class SkillSpec(BaseModel):
    """单条业务技能定义。"""

    name: str
    agents: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    content: str
    source_file: str = ""


class DynamicSkillLoader:
    """
    动态 Skills 加载器：
    - 支持从目录自动解析 Markdown（Frontmatter）与 JSON 技能文件；
    - 运行时根据目标 SubAgent 类型与用户消息关键词按需匹配并组装提示词片段。
    """

    def __init__(self, skills_dir: Path | str = DEFAULT_SKILLS_DIR) -> None:
        self.skills_dir = Path(skills_dir)
        self._skills: list[SkillSpec] = []
        self.reload()

    @staticmethod
    def _parse_markdown_skill(path: Path) -> SkillSpec:
        raw = path.read_text(encoding="utf-8").strip()
        meta: dict[str, str] = {}
        body = raw

        fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, re.DOTALL)
        if fm_match:
            fm_block, body = fm_match.group(1), fm_match.group(2).strip()
            for line in fm_block.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip().lower()] = v.strip()

        agents = [a.strip() for a in meta.get("agents", "").split(",") if a.strip()]
        keywords = [kw.strip() for kw in meta.get("keywords", "").split(",") if kw.strip()]
        return SkillSpec(
            name=meta.get("name", path.stem),
            agents=agents,
            keywords=keywords,
            content=body,
            source_file=path.name,
        )

    @staticmethod
    def _parse_json_skill(path: Path) -> SkillSpec:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return SkillSpec(
            name=str(data.get("name", path.stem)),
            agents=[str(a).strip() for a in data.get("agents", []) if str(a).strip()],
            keywords=[str(k).strip() for k in data.get("keywords", []) if str(k).strip()],
            content=str(data.get("content", "")).strip(),
            source_file=path.name,
        )

    def reload(self) -> int:
        """重新扫描技能目录并缓存到内存。"""
        loaded: list[SkillSpec] = []
        if self.skills_dir.exists():
            for path in sorted(self.skills_dir.iterdir()):
                if not path.is_file():
                    continue
                if path.suffix.lower() == ".md":
                    loaded.append(self._parse_markdown_skill(path))
                elif path.suffix.lower() == ".json":
                    loaded.append(self._parse_json_skill(path))
        self._skills = loaded
        return len(loaded)

    @property
    def all_skills(self) -> list[SkillSpec]:
        return list(self._skills)

    def match_skills(self, agent_name: str, user_query: str) -> list[SkillSpec]:
        """按 Agent 类型绑定 + 用户消息关键词触发，按需筛选当前轮次应注入的技能。"""
        matched: list[SkillSpec] = []
        seen: set[str] = set()
        query_lower = user_query.lower()

        for skill in self._skills:
            agent_hit = agent_name in skill.agents
            keyword_hit = any(kw.lower() in query_lower for kw in skill.keywords)
            # 绑定当前 Agent 必选；或用户消息命中跨业务紧急关键词（如突发投诉）时动态叠加
            if agent_hit or (keyword_hit and "emergency" in skill.name):
                if skill.name not in seen:
                    seen.add(skill.name)
                    matched.append(skill)
        return matched

    def render_prompt_injection(self, agent_name: str, user_query: str) -> tuple[list[str], str]:
        """返回 (命中的技能名称列表, 可直接注入 System Prompt 的规范文本)。"""
        skills = self.match_skills(agent_name, user_query)
        if not skills:
            return [], ""
        names = [s.name for s in skills]
        blocks = [f"【已激活技能: {s.name} ({s.source_file})】\n{s.content}" for s in skills]
        return names, "\n\n".join(blocks)