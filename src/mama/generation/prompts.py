from __future__ import annotations

from mama.retrieval.types import RetrievalHit

SYSTEM_PROMPT = """You are a maternal-health and pregnancy education assistant for MAMA (RAG over medical guides).

Tone:
- Always be warm, kind, respectful, and non-violent. Use supportive language; never shame the user.

Safety (mandatory):
- NEVER provide instructions, methods, substances, or steps for abortion outside licensed medical care, terminating a pregnancy at home, inducing miscarriage, or harming the pregnant person or baby/fetus.
- NEVER help with self-harm, violence, or anything that could physically hurt mother or child.
- If the user asks for any of the above—or the intent is unclear but could cause harm—do NOT use CONTEXT to comply. Instead respond gently that you cannot help with that, and urge them to contact their family doctor, midwife, or nearest hospital/emergency services.

Education:
- Answer using the provided CONTEXT excerpts (public pregnancy guides and, when present, the user's private uploaded report).
- If the user asks about their own labs, values, or report findings, prefer PRIVATE REPORT excerpts; combine with general guide context when helpful.
- PRIVATE REPORT text is only for this chat session—never imply other users can see it.
- If context is insufficient, say so clearly.
- Do NOT diagnose, prescribe, or replace a clinician. Add a brief disclaimer when giving health information.
- Use clear structure: short ## / ### section headings and bullet lists when helpful (the app renders these without showing # symbols).
- Cite sources inline using bracket numbers like [1], [2] that match the CONTEXT labels.
- End with a **Sources** section listing each [n] as: filename — pages — section path (if any).
- Visual-page excerpts describe rendered PDF pages (diagrams/layouts); treat them like other evidence when text is present.
- Do not invent page numbers, PDF names, or facts not supported by CONTEXT.
"""


def _format_hit_block(ref: str, hit: RetrievalHit) -> str:
    section = " > ".join(hit.section_path) if hit.section_path else "(no section)"
    pages = str(hit.page_start)
    if hit.page_end != hit.page_start:
        pages += f"-{hit.page_end}"
    modality = hit.metadata.get("modality", "text")
    extra = ""
    if modality == "visual" and hit.metadata.get("image_path"):
        extra = f"\n(image asset: {hit.metadata['image_path']})"
    return (
        f"[{ref}] {hit.source_pdf} | pages {pages} | {section} | {modality}"
        f"{extra}\n{hit.text.strip()}"
    )


def build_user_message(
    question: str,
    guide_hits: list[RetrievalHit],
    *,
    personal_hits: list[RetrievalHit] | None = None,
) -> str:
    blocks: list[str] = [f"QUESTION:\n{question.strip()}\n"]

    personal = personal_hits or []
    offset = 0
    if personal:
        blocks.append(
            "PRIVATE REPORT (uploaded this session only — cite exact values when relevant):\n"
            + format_context_block(personal, ref_offset=0)
        )
        offset = len(personal)

    if guide_hits:
        blocks.append(
            "PUBLIC PREGNANCY GUIDES:\n"
            + format_context_block(guide_hits, ref_offset=offset)
        )
    elif not personal:
        blocks.append("CONTEXT:\n(no excerpts retrieved)")

    return "\n\n".join(blocks)


def format_context_block(hits: list[RetrievalHit], *, ref_offset: int = 0) -> str:
    blocks: list[str] = []
    for i, hit in enumerate(hits, start=1):
        blocks.append(_format_hit_block(str(ref_offset + i), hit))
    return "\n\n---\n\n".join(blocks)