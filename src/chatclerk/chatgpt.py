"""Convert data export from chatgpt.com to Markdown."""

import json
import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast
from urllib.parse import quote

from chatclerk.argparse import Args, build_argument_parser
from chatclerk.datetime import (
    conversation_filename,
    iso_timestamp_to_str,
    unix_timestamp_to_str,
)

DEEP_RESEARCH_RESOURCE_PREFIX: Final = "/Deep Research App/"
DEEP_RESEARCH_CONNECTOR_ID: Final = "connector_openai_deep_research"

logger: Final = logging.getLogger(__name__)
ASSET_FILENAMES_PATH: Final = "conversation_asset_file_names.json"
SUPPORTED_IMAGE_EXTENSIONS: Final = {".jpeg", ".jpg", ".png"}
CITATION_START: Final = "\ue200"
CITATION_END: Final = "\ue201"
CITATION_SEPARATOR: Final = "\ue202"
CITATION_PATTERN: Final = re.compile(
    rf"[ \t]?{CITATION_START}cite(?P<references>"
    rf"(?:{CITATION_SEPARATOR}[^{CITATION_START}{CITATION_END}]+)+)"
    rf"{CITATION_END}"
)


def _get_user_dir(input_dir: Path) -> Path:
    """Determine the ChatGPT user directory path from `user.json`.

    Args:
        input_dir: Path to the directory containing the ChatGPT export data.

    Returns:
        Absolute path to the user directory containing exported images.
    """
    user_json_path = input_dir.joinpath("user.json")
    with user_json_path.open() as f:
        user_data = json.load(f)
    return input_dir.joinpath(user_data["id"])


@dataclass(frozen=True)
class ImageInfo:
    """Representation of a generated image in a ChatGPT conversation.

    Attributes:
        asset: The asset pointer URI (e.g., `sediment://...`).
        width: Image width in pixels, or `None` if unavailable.
        height: Image height in pixels, or `None` if unavailable.
        gen_id: DALL-E generation ID, or `None` if unavailable.
        filename: Filename for the exported image file.
    """

    asset: str
    width: int | None
    height: int | None
    gen_id: str | None
    filename: str


@dataclass(frozen=True)
class Message:
    """Representation of a message in a ChatGPT conversation.

    Attributes:
        role: The sender's role (user, assistant, or tool).
        content: The text content of the message.
        timestamp: Unix timestamp when the message was created, or `None`.
        metadata: Additional metadata associated with the message.
        images: List of generated image metadata.
        deep_research: Deep Research report and plan metadata, if present.
    """

    role: str
    content: str
    timestamp: float | None
    metadata: dict[str, Any]
    images: list[ImageInfo] = field(default_factory=list)
    deep_research: DeepResearchInfo | None = None


@dataclass
class CitationRegistry:
    """Document-wide Markdown footnote registry."""

    definitions: list[tuple[str, str]] = field(default_factory=list)
    numbers_by_url: dict[str, int] = field(default_factory=dict)

    def reference(self, title: str, url: str) -> str:
        """Register a citation and return its Markdown footnote reference."""
        number = self.numbers_by_url.get(url)
        if number is None:
            number = len(self.definitions) + 1
            self.numbers_by_url[url] = number
            self.definitions.append((title, url))
        return f"[^{number}]"

    def format_definitions(self) -> str | None:
        """Format all registered citations as Markdown footnote definitions."""
        if not self.definitions:
            return None

        lines = []
        for number, (title, url) in enumerate(self.definitions, 1):
            label = title or url
            lines.append(f"[^{number}]: [{label}]({url})")
        return "\n".join(lines)


@dataclass(frozen=True)
class DeepResearchStep:
    """Representation of a Deep Research plan step."""

    text: str
    status: str


@dataclass(frozen=True)
class DeepResearchInfo:
    """Representation of Deep Research metadata embedded in widget state."""

    status: str
    plan_title: str
    plan_steps: list[DeepResearchStep] = field(default_factory=list)
    last_updated_at: str | None = None
    research_started_at: str | None = None
    research_stopped_at: str | None = None


def clean_text(text: str) -> str:
    """Remove private-use characters while retaining citation markers.

    ChatGPT uses private use area characters for internal formatting.
    This function strips them to produce clean output text.

    Args:
        text: The text to clean.

    Returns:
        Text with private use area characters removed.
    """
    private_use_start = 0xE000
    private_use_end = 0xF8FF
    cleaned: list[str] = []
    cursor = 0

    for citation_match in CITATION_PATTERN.finditer(text):
        preceding_text = text[cursor : citation_match.start()]
        cleaned.extend(
            char
            for char in preceding_text
            if not (private_use_start <= ord(char) <= private_use_end)
        )
        cleaned.append(citation_match.group())
        cursor = citation_match.end()

    cleaned.extend(
        char
        for char in text[cursor:]
        if not (private_use_start <= ord(char) <= private_use_end)
    )
    return "".join(cleaned)


def _iso_timestamp_or_none(timestamp: object) -> str | None:
    """Convert an ISO 8601 timestamp to a human-readable string if possible."""
    if not isinstance(timestamp, str) or not timestamp:
        return None

    try:
        return iso_timestamp_to_str(timestamp)
    except ValueError:
        logger.debug("Failed to parse ISO timestamp: %s", timestamp)
        return None


def _dat_image_extension(asset_file: Path) -> str | None:
    """Determine the image extension for an exported `.dat` asset."""
    manifest_path = asset_file.parent.joinpath(ASSET_FILENAMES_PATH)
    try:
        with manifest_path.open() as manifest_file:
            manifest = json.load(manifest_file)
    except FileNotFoundError, json.JSONDecodeError, OSError:
        logger.debug("Could not read asset filename manifest: %s", manifest_path)
    else:
        original_filename = manifest.get(asset_file.name)
        if isinstance(original_filename, str):
            extension = Path(original_filename).suffix.lower()
            if extension in SUPPORTED_IMAGE_EXTENSIONS:
                return extension

    try:
        with asset_file.open("rb") as stream:
            signature = stream.read(8)
    except OSError:
        logger.debug("Could not read asset file: %s", asset_file)
        return None

    if signature.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if signature.startswith(b"\xff\xd8\xff"):
        return ".jpeg"

    return None


def _resolve_image_file(asset_id: str, user_dir: Path) -> tuple[Path, str] | None:
    """Resolve an image asset to its source path and safe destination filename."""
    matching_files = list(user_dir.glob(f"{asset_id}-*.png"))
    if matching_files:
        source_file = matching_files[0]
        return source_file, source_file.name

    export_dir = user_dir.parent
    for pattern in [f"{asset_id}-*.jpeg", f"{asset_id}-*.jpg"]:
        matching_files = list(export_dir.glob(pattern))
        if matching_files:
            source_file = matching_files[0]
            return source_file, source_file.name

    dat_file = export_dir.joinpath(f"{asset_id}.dat")
    if dat_file.is_file() and (extension := _dat_image_extension(dat_file)):
        return dat_file, f"{asset_id}{extension}"

    return None


def _find_image_file(asset_id: str, user_dir: Path) -> str:
    """Find the destination filename for an image asset.

    Args:
        asset_id: The asset ID to search for.
        user_dir: Path to the user directory containing exported images.

    Returns:
        The filename of the found image, or a default PNG filename.
    """
    if resolved := _resolve_image_file(asset_id, user_dir):
        return resolved[1]

    # Default to PNG if not found
    return f"{asset_id}.png"


def _process_image_asset(part: dict[str, Any], user_dir: Path) -> tuple[str, ImageInfo]:
    """Process an image asset pointer and extract image metadata.

    Args:
        part: Dictionary containing image asset pointer data.
        user_dir: Path to the user directory containing exported images.

    Returns:
        A tuple containing a placeholder text string and an `ImageInfo` object
        with image metadata including asset ID, dimensions, generation ID, and
        filename.
    """
    width = part.get("width")
    height = part.get("height")
    asset = part.get("asset_pointer", "")

    part_metadata = part.get("metadata", {})
    dalle_meta = part_metadata.get("dalle") or {}
    generation_meta = part_metadata.get("generation") or {}
    gen_id = cast(
        "str | None", generation_meta.get("gen_id") or dalle_meta.get("gen_id")
    )

    asset_id = asset.removeprefix("sediment://")
    filename = _find_image_file(asset_id, user_dir)

    image_info = ImageInfo(asset, width, height, gen_id, filename)

    width_str = str(width) if width else "unknown"
    height_str = str(height) if height else "unknown"
    placeholder = f"*[Generated Image: {width_str}x{height_str}]*"
    logger.debug("Found generated image: %sx%s", width_str, height_str)

    return placeholder, image_info


def _process_multimodal_content(
    content_obj: dict[str, Any],
    role: str,
    metadata: dict[str, Any],
    timestamp: float | None,
    user_dir: Path,
) -> Message | None:
    """Process multimodal message content containing text and images.

    Args:
        content_obj: Dictionary containing the message content.
        role: The sender's role (user, assistant, or tool).
        metadata: Additional metadata associated with the message.
        timestamp: Unix timestamp when the message was created, or `None`.
        user_dir: Path to the user directory containing exported images.

    Returns:
        A `Message` object if valid content exists, otherwise `None`.
    """
    parts = content_obj.get("parts", [])
    content_items: list[str] = []
    image_list: list[ImageInfo] = []

    for part in parts:
        if isinstance(part, dict):
            part_type = part.get("content_type", "")
            if part_type == "image_asset_pointer":
                placeholder, image_info = _process_image_asset(part, user_dir)
                content_items.append(placeholder)
                image_list.append(image_info)
            elif part_type == "audio_transcription":
                transcript = part.get("text", "")
                if isinstance(transcript, str) and (stripped := transcript.strip()):
                    content_items.append(stripped)
            else:
                content_items.append(_format_export_data(part))
        elif isinstance(part, str) and (stripped := part.strip()):
            content_items.append(stripped)

    if content_items or image_list or metadata.get("attachments"):
        content = "\n\n".join(content_items) if content_items else ""
        content = clean_text(content)

        return Message(role, content, timestamp, metadata, image_list)

    return None


def _process_regular_content(
    content_obj: dict[str, Any],
    role: str,
    metadata: dict[str, Any],
    timestamp: float | None,
) -> Message | None:
    """Process regular text message content.

    Args:
        content_obj: Dictionary containing the message content.
        role: The sender's role (user, assistant, or tool).
        metadata: Additional metadata associated with the message.
        timestamp: Unix timestamp when the message was created, or `None`.

    Returns:
        A `Message` object if valid content exists, otherwise `None`.
    """
    parts = content_obj.get("parts", [])
    content = "\n".join(str(part) for part in parts if part)

    content = clean_text(content)
    content_stripped = content.strip()

    if content_stripped or metadata.get("attachments"):
        return Message(role, content_stripped, timestamp, metadata)

    return None


def _process_code_content(
    content_obj: dict[str, Any],
    role: str,
    metadata: dict[str, Any],
    timestamp: float | None,
) -> Message | None:
    """Process code message content."""
    content = clean_text(content_obj.get("text", "")).strip()
    if not content:
        return None

    language = content_obj.get("language", "")
    if isinstance(language, str) and language:
        content = f"```{language}\n{content}\n```"

    return Message(role, content, timestamp, metadata)


def _parse_deep_research_info(widget_state: dict[str, Any]) -> DeepResearchInfo | None:
    """Parse Deep Research plan and status details from widget state."""
    plan = widget_state.get("plan") or {}
    steps_data = plan.get("steps") or []
    plan_steps: list[DeepResearchStep] = []

    for step in steps_data:
        if not isinstance(step, dict):
            continue

        text = step.get("text", "")
        if not isinstance(text, str) or not text.strip():
            continue

        status = step.get("status", "")
        if not isinstance(status, str):
            status = ""

        plan_steps.append(DeepResearchStep(text.strip(), status))

    status = widget_state.get("status", "")
    if not isinstance(status, str):
        status = ""

    plan_title = plan.get("title", "")
    if not isinstance(plan_title, str):
        plan_title = ""

    last_updated_at = _iso_timestamp_or_none(widget_state.get("last_updated_at"))
    research_started_at = _iso_timestamp_or_none(
        widget_state.get("research_started_at")
    )
    research_stopped_at = _iso_timestamp_or_none(
        widget_state.get("research_stopped_at")
    )

    if not any(
        [
            status,
            plan_title,
            plan_steps,
            last_updated_at,
            research_started_at,
            research_stopped_at,
        ]
    ):
        return None

    return DeepResearchInfo(
        status=status,
        plan_title=plan_title,
        plan_steps=plan_steps,
        last_updated_at=last_updated_at,
        research_started_at=research_started_at,
        research_stopped_at=research_stopped_at,
    )


def _extract_deep_research_widget_state(
    metadata: dict[str, Any],
) -> dict[str, Any] | None:
    """Extract Deep Research widget state JSON from message metadata."""
    widget_state = metadata.get("widget_state")
    if isinstance(widget_state, str):
        try:
            parsed = json.loads(widget_state)
        except json.JSONDecodeError:
            logger.debug("Failed to decode widget_state JSON")
        else:
            return cast("dict[str, Any]", parsed)

    chatgpt_sdk = metadata.get("chatgpt_sdk") or {}
    widget_state = chatgpt_sdk.get("widget_state")
    if isinstance(widget_state, str):
        try:
            parsed = json.loads(widget_state)
        except json.JSONDecodeError:
            logger.debug("Failed to decode chatgpt_sdk.widget_state JSON")
        else:
            return cast("dict[str, Any]", parsed)

    return None


def _build_deep_research_message(
    message: dict[str, Any], metadata: dict[str, Any], user_dir: Path
) -> Message | None:
    """Build a synthetic message for Deep Research content embedded in metadata."""
    widget_state = _extract_deep_research_widget_state(metadata)
    if not widget_state:
        return None

    deep_research = _parse_deep_research_info(widget_state)
    report_message = widget_state.get("report_message")

    if isinstance(report_message, dict):
        author = report_message.get("author", {})
        role = author.get("role", "assistant")
        if not isinstance(role, str) or not role:
            role = "assistant"

        report_metadata = report_message.get("metadata", {})
        if not isinstance(report_metadata, dict):
            report_metadata = {}

        if report := _process_message_content(
            report_message, role, report_metadata, user_dir
        ):
            return Message(
                report.role,
                report.content,
                report.timestamp,
                report.metadata,
                report.images,
                deep_research,
            )

    if deep_research is None:
        return None

    timestamp = message.get("create_time")
    if isinstance(timestamp, int):
        timestamp = float(timestamp)
    elif not isinstance(timestamp, float):
        timestamp = None

    return Message("assistant", "", timestamp, {}, deep_research=deep_research)


def _is_deep_research_message(
    message: dict[str, Any], metadata: dict[str, Any]
) -> bool:
    """Check whether a message belongs to the Deep Research app flow."""
    if _extract_deep_research_widget_state(metadata):
        return True

    invoked_resource = metadata.get("invoked_resource") or {}
    resource_uri = invoked_resource.get("resource_uri", "")
    if isinstance(resource_uri, str) and resource_uri.startswith(
        DEEP_RESEARCH_RESOURCE_PREFIX
    ):
        return True

    chatgpt_sdk = metadata.get("chatgpt_sdk") or {}
    if chatgpt_sdk.get("attribution_id") == DEEP_RESEARCH_CONNECTOR_ID:
        return True

    content = message.get("content", {})
    parts = content.get("parts", [])
    for part in parts:
        if isinstance(part, str) and DEEP_RESEARCH_RESOURCE_PREFIX in part:
            return True

    return False


def _deep_research_dedupe_id(node_id: str, metadata: dict[str, Any]) -> str:
    """Build a stable dedupe identifier for a Deep Research message."""
    widget_state = _extract_deep_research_widget_state(metadata) or {}
    report_message = widget_state.get("report_message")
    if isinstance(report_message, dict) and isinstance(report_message.get("id"), str):
        return cast("str", report_message["id"])
    return node_id


def _process_message_content(
    message: dict[str, Any], role: str, metadata: dict[str, Any], user_dir: Path
) -> Message | None:
    """Process message content based on its type.

    Dispatches to appropriate handler based on content type (multimodal or regular).

    Args:
        message: Dictionary containing the raw message data.
        role: The sender's role (user, assistant, or tool).
        metadata: Additional metadata associated with the message.
        user_dir: Path to the user directory containing exported images.

    Returns:
        A `Message` object if valid content exists, otherwise `None`.
    """
    content_obj = message.get("content", {})
    content_type = content_obj.get("content_type", "")
    timestamp = message.get("create_time")

    if content_type == "thoughts":
        thoughts = []
        for thought in content_obj.get("thoughts", []):
            summary = thought.get("summary", "")
            text = thought.get("content", "")
            if not text:
                text = "\n".join(thought.get("chunks") or [])
            thoughts.append("\n\n".join(value for value in [summary, text] if value))
        content = "\n\n".join(thoughts)
        return Message(role, f"### Thinking\n\n{content}", timestamp, metadata)

    if content_type == "reasoning_recap":
        return Message(role, content_obj.get("content", ""), timestamp, metadata)

    if content_type == "multimodal_text":
        return _process_multimodal_content(
            content_obj, role, metadata, timestamp, user_dir
        )

    if content_type == "code":
        return _process_code_content(content_obj, role, metadata, timestamp)

    if content_type == "text":
        return _process_regular_content(content_obj, role, metadata, timestamp)

    return Message(role, _format_export_data(content_obj), timestamp, metadata)


def _extract_message_from_node(
    node_id: str, message: dict[str, Any], user_dir: Path, deep_research_ids: set[str]
) -> Message | None:
    """Extract a renderable message from a conversation node."""
    author = message.get("author", {})
    role = author.get("role", "")
    metadata = message.get("metadata", {})

    if role not in ["user", "assistant", "tool"]:
        return None

    deep_research_message = _build_deep_research_message(message, metadata, user_dir)
    if deep_research_message is not None:
        dedupe_id = _deep_research_dedupe_id(node_id, metadata)
        if dedupe_id in deep_research_ids:
            return None
        deep_research_ids.add(dedupe_id)
        return deep_research_message

    if _is_deep_research_message(message, metadata):
        logger.debug("Skipping Deep Research plumbing message: %s", role)
        return None

    if metadata.get("is_visually_hidden_from_conversation"):
        logger.debug("Skipping hidden message: %s", role)
        return None

    return _process_message_content(message, role, metadata, user_dir)


def _traverse_message_tree(
    mapping: dict[str, Any], user_dir: Path, start_id: str | None = None
) -> list[Message]:
    """Traverse the conversation message tree to extract all messages.

    ChatGPT exports conversations as a tree structure to support branching. Older
    exports include child links, while newer exports include only parent links.
    This function performs a depth-first traversal to extract messages in order.

    Args:
        mapping: Dictionary mapping node IDs to message nodes.
        user_dir: Path to the user directory containing exported images.
        start_id: Optional ID of the node to start traversal from. If omitted,
            root nodes are discovered from their parent links.

    Returns:
        List of `Message` objects in conversation order.
    """
    messages: list[Message] = []
    deep_research_ids: set[str] = set()
    visited_ids: set[str] = set()
    inferred_children: dict[str, list[str]] = {node_id: [] for node_id in mapping}

    for node_id, node in mapping.items():
        parent_id = node.get("parent")
        if isinstance(parent_id, str) and parent_id in inferred_children:
            inferred_children[parent_id].append(node_id)

    def _visit(node_id: str) -> None:
        if node_id not in mapping or node_id in visited_ids:
            return

        visited_ids.add(node_id)
        node = mapping[node_id]

        message = node.get("message")
        msg = (
            _extract_message_from_node(node_id, message, user_dir, deep_research_ids)
            if message is not None
            else None
        )
        if msg is not None:
            messages.append(msg)

        explicit_children = node.get("children")
        children = (
            explicit_children
            if isinstance(explicit_children, list)
            else inferred_children[node_id]
        )
        for child_id in children:
            if isinstance(child_id, str):
                _visit(child_id)

    if start_id is not None:
        root_ids = [start_id]
    else:
        root_ids = [
            node_id for node_id, node in mapping.items() if node.get("parent") is None
        ]
        root_ids.extend(mapping)

    for node_id in root_ids:
        _visit(node_id)

    return messages


def _format_search_results(metadata: dict[str, Any]) -> str | None:
    """Format web search results as a Markdown list.

    Args:
        metadata: Message metadata dictionary potentially containing search
            results.

    Returns:
        Formatted Markdown string of search results, or `None` if no results.
    """
    search_result_groups = metadata.get("search_result_groups", [])
    if not search_result_groups:
        return None

    result_lines = ["\n*Web search results:*"]

    for group in search_result_groups:
        if group.get("type") != "search_result_group":
            continue

        entries = group.get("entries", [])
        for entry in entries:
            title = entry.get("title", "")
            url = entry.get("url", "")
            snippet = entry.get("snippet", "")

            if url:
                result_lines.append(f"- [{title}]({url})")
                if snippet:
                    result_lines.append(f"  > {snippet.strip()}")

    if len(result_lines) > 1:
        logger.debug("Formatted %d search results", len(result_lines) - 1)
        return "\n".join(result_lines)

    return None


def _content_reference_map(metadata: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Map ChatGPT content-reference identifiers to citation details."""
    references: dict[str, tuple[str, str]] = {}

    for content_reference in metadata.get("content_references", []):
        for item in content_reference.get("items") or []:
            title = item.get("title", "")
            url = item.get("url", "")
            if not isinstance(url, str) or not url:
                continue
            if not isinstance(title, str):
                title = ""

            for reference in item.get("refs") or []:
                ref_type = reference.get("ref_type")
                ref_index = reference.get("ref_index")
                if isinstance(ref_type, str) and isinstance(ref_index, int):
                    references[f"{ref_type}{ref_index}"] = (title, url)

    return references


def _resolve_content_citations(
    content: str, metadata: dict[str, Any], registry: CitationRegistry
) -> str:
    """Replace ChatGPT inline citation markers with Markdown footnotes."""
    references = _content_reference_map(metadata)

    def replace(match: re.Match[str]) -> str:
        footnotes: list[str] = []
        raw_references = match.group("references")
        for raw_reference in raw_references.split(CITATION_SEPARATOR):
            if not raw_reference:
                continue
            citation = next(
                (
                    details
                    for identifier, details in references.items()
                    if raw_reference.endswith(identifier)
                ),
                None,
            )
            if citation is not None:
                footnote = registry.reference(*citation)
                if footnote not in footnotes:
                    footnotes.append(footnote)
        return "".join(footnotes)

    return CITATION_PATTERN.sub(replace, content)


def _format_citations(
    metadata: dict[str, Any], registry: CitationRegistry
) -> str | None:
    """Format legacy citations as Markdown footnote references.

    Args:
        metadata: Message metadata dictionary potentially containing citations.
        registry: Document-wide Markdown footnote registry.

    Returns:
        Markdown footnote references, or `None` if no citations.
    """
    citations = metadata.get("citations", [])
    if not citations:
        return None

    references: list[str] = []
    for citation in citations:
        metadata_obj = citation.get("metadata", {})
        url = metadata_obj.get("url", "")
        title = metadata_obj.get("title", "")

        if not isinstance(url, str) or not url:
            continue
        if not isinstance(title, str):
            title = ""
        reference = registry.reference(title, url)
        if reference not in references:
            references.append(reference)

    if references:
        logger.debug("Formatted %d citations", len(references))
        return f"*Citations:* {' '.join(references)}"

    return None


def _format_message_content(content: str) -> str:
    """Format message content, applying syntax highlighting to JSON.

    Args:
        content: The message content to format.

    Returns:
        Formatted content with JSON in code blocks if applicable.
    """
    content = content.strip()

    if content.startswith("{") and content.endswith("}"):
        try:
            formatted_json = json.dumps(json.loads(content), indent=2)
        except json.JSONDecodeError, ValueError:
            return content
        else:
            return f"```json\n{formatted_json}\n```"

    return content


def _format_deep_research(message: Message) -> str | None:
    """Format Deep Research metadata as Markdown."""
    deep_research = message.deep_research
    if deep_research is None:
        return None

    lines = ["*Deep Research*"]

    if deep_research.status:
        status = deep_research.status.replace("_", " ").title()
        lines.append(f"- Status: {status}")
    if deep_research.research_started_at:
        lines.append(f"- Started: {deep_research.research_started_at}")
    if deep_research.research_stopped_at:
        lines.append(f"- Completed: {deep_research.research_stopped_at}")
    elif deep_research.last_updated_at:
        lines.append(f"- Last Updated: {deep_research.last_updated_at}")

    if deep_research.plan_title:
        lines.append("")
        lines.append("### Research Plan")
        lines.append(f"*{deep_research.plan_title}*")
    elif deep_research.plan_steps:
        lines.append("")
        lines.append("### Research Plan")

    status_prefixes = {"completed": "[x]", "in_progress": "[-]", "pending": "[ ]"}
    for step in deep_research.plan_steps:
        prefix = status_prefixes.get(step.status, "[ ]")
        lines.append(f"- {prefix} {step.text}")

    return "\n".join(lines)


def _format_message(
    message: Message,
    citation_registry: CitationRegistry,
    image_subdir: str = "",
    image_index_offset: int = 0,
    asset_links: dict[str, str] | None = None,
) -> str:
    """Format a single message as Markdown.

    Args:
        message: The message to format.
        citation_registry: Document-wide Markdown footnote registry.
        image_subdir: The conversation's image subdirectory.
        image_index_offset: Starting index for numbering images in this message.
        asset_links: Exported library files indexed by their identifiers.

    Returns:
        The formatted message as a Markdown string.
    """
    if message.role == "tool":
        header = "## Tool Output"
    else:
        header = f"## {message.role.title()}"

    timestamp_str = ""
    if message.timestamp:
        timestamp_str = f"\n\n*{unix_timestamp_to_str(message.timestamp)}*"

    content_parts: list[str] = []

    if deep_research := _format_deep_research(message):
        content_parts.append(deep_research)

    if message.content:
        resolved_content = _resolve_content_citations(
            message.content, message.metadata, citation_registry
        )
        formatted_content = _format_message_content(resolved_content)
        content_parts.append(formatted_content)

    if message.images:
        for i, image_info in enumerate(message.images):
            image_num = image_index_offset + i + 1

            if image_subdir:
                image_path = f"{image_subdir}/{image_info.filename}"
            else:
                image_path = image_info.filename

            width_str = str(image_info.width) if image_info.width else "unknown"
            height_str = str(image_info.height) if image_info.height else "unknown"
            image_md = (
                f"![Generated Image {image_num} "
                f"({width_str}x{height_str})]({quote(image_path)})"
            )
            content_parts.append(image_md)

    if search_results := _format_search_results(message.metadata):
        content_parts.append(search_results)

    if citations := _format_citations(message.metadata, citation_registry):
        content_parts.append(citations)

    content_parts.extend(_format_attachments(message.metadata, asset_links or {}))

    content = "\n\n".join(content_parts)
    return f"{header}{timestamp_str}\n\n{content}"


def _convert_to_markdown(
    conversation: dict[str, Any],
    user_dir: Path,
    image_subdir: str,
    asset_links: dict[str, str] | None = None,
) -> tuple[str, list[ImageInfo]]:
    """Convert a ChatGPT conversation to Markdown format.

    Args:
        conversation: Dictionary containing the conversation data.
        user_dir: Path to the user directory containing exported images.
        image_subdir: The conversation's image subdirectory.
        asset_links: Exported library files indexed by their identifiers.

    Returns:
        A tuple containing the formatted Markdown string and a list of
        `ImageInfo` objects.
    """
    title = conversation.get("title", "Untitled")
    conversation_id = conversation.get("conversation_id") or conversation.get("id", "")
    create_time = conversation.get("create_time")
    update_time = conversation.get("update_time")
    is_archived = conversation.get("is_archived", False)
    model_slug = conversation.get("default_model_slug", "unknown")

    logger.info("Converting: %s (%s)", title, conversation_id)

    header_parts = [f"# {title}\n", f"- **Conversation ID:** {conversation_id}"]

    if create_time:
        header_parts.append(f"- **Created:** {unix_timestamp_to_str(create_time)}")
    if update_time:
        header_parts.append(f"- **Updated:** {unix_timestamp_to_str(update_time)}")

    header_parts.append(f"- **Archived:** {'Yes' if is_archived else 'No'}")
    header_parts.append(f"- **Model:** {model_slug}\n")

    mapping = conversation.get("mapping", {})
    messages = _traverse_message_tree(mapping, user_dir)

    messages = sorted(messages, key=lambda m: m.timestamp or 0)

    logger.debug("Extracted %d visible messages", len(messages))

    all_images = [*message.images for message in messages]

    message_blocks: list[str] = []
    citation_registry = CitationRegistry()
    image_counter = 0
    for message in messages:
        message_block = _format_message(
            message, citation_registry, image_subdir, image_counter, asset_links
        )
        if message_block:
            message_blocks.append(message_block)
        if message.images:
            image_counter += len(message.images)

    header = "\n".join(header_parts)
    messages_section = "\n\n".join(message_blocks)
    if footnotes := citation_registry.format_definitions():
        messages_section = f"{messages_section}\n\n{footnotes}"

    export_data = _format_export_data(conversation)
    files = _format_asset_links(conversation, asset_links or {})
    return (
        f"{header}\n{messages_section}{files}\n\n## Export data\n\n{export_data}\n",
        all_images,
    )


def _copy_conversation_images(
    image_subdir: str, images: list[ImageInfo], output_dir: Path, user_dir: Path
) -> None:
    """Copy conversation images to a subdirectory in the output location.

    Args:
        image_subdir: The conversation's image subdirectory.
        images: List of `ImageInfo` objects.
        output_dir: Base output directory for processed conversations.
        user_dir: Path to the user directory containing source images.
    """
    if not images:
        return

    image_dir = output_dir.joinpath(image_subdir)
    image_dir.mkdir(exist_ok=True)

    for image_info in images:
        if not image_info.filename:
            logger.warning("No filename for asset: %s", image_info.asset)
            continue

        asset_id = image_info.asset.removeprefix("sediment://")
        resolved = _resolve_image_file(asset_id, user_dir)
        if resolved is None:
            logger.warning("Image not found for asset: %s", asset_id)
            continue

        source_file, filename = resolved
        dest_file = image_dir.joinpath(filename)

        shutil.copy2(source_file, dest_file)
        logger.debug("Copied image: %s -> %s", source_file.name, dest_file.name)


def _format_attachments(
    metadata: dict[str, Any], asset_links: dict[str, str]
) -> list[str]:
    """Link attachment files and identify binaries missing from the export."""
    lines = []
    for attachment in metadata.get("attachments", []):
        name = attachment.get("name", attachment.get("id", "Attachment"))
        link = asset_links.get(attachment.get("id", "")) or asset_links.get(
            attachment.get("library_file_id", "")
        )
        lines.append(
            f"*Attachment:* [{name}]({link})"
            if link
            else f"*Attachment:* {name} (file not included in the export)"
        )
    return lines


def _format_asset_links(data: object, asset_links: dict[str, str]) -> str:
    """Link library files referenced anywhere in a conversation or report."""
    if not asset_links:
        return ""
    links: dict[str, str] = {}

    def _visit(value: object) -> None:
        if isinstance(value, dict):
            for item in value.values():
                _visit(item)
        elif isinstance(value, list):
            for item in value:
                _visit(item)
        elif isinstance(value, str):
            identifier = value.removeprefix("sediment://")
            link = asset_links.get(identifier)
            if link:
                links[link] = identifier

    _visit(data)
    if not links:
        return ""
    return "\n\n## Files\n\n" + "\n".join(
        f"- [{identifier}]({link})" for link, identifier in links.items()
    )


def _format_export_data(data: object) -> str:
    """Preserve export fields as JSON, including text containing Markdown fences."""
    text = json.dumps(data, ensure_ascii=False, indent=2)
    longest_run = max(
        (match.end() - match.start() for match in re.finditer(r"`+", text)), default=0
    )
    fence = "`" * max(3, longest_run + 1)
    return f"{fence}json\n{text}\n{fence}"


def _load_conversations(input_dir: Path) -> list[dict[str, Any]]:
    """Load the logical conversation file, including manifest-listed shards."""
    manifest_path = input_dir.joinpath("export_manifest.json")
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        filenames = (
            manifest.get("logical_files", {})
            .get("conversations.json", {})
            .get("files", [])
        )
    else:
        filenames = []
    if not filenames:
        filenames = (
            ["conversations.json"]
            if input_dir.joinpath("conversations.json").is_file()
            else [path.name for path in sorted(input_dir.glob("conversations-*.json"))]
        )
    if not filenames:
        msg = "No conversation files found in the export"
        raise FileNotFoundError(msg)
    conversations: list[dict[str, Any]] = []
    input_root = input_dir.resolve()
    for filename in filenames:
        path = input_dir.joinpath(filename).resolve()
        if not path.is_relative_to(input_root):
            msg = "Conversation manifest path is outside the export directory"
            raise ValueError(msg)
        conversations.extend(json.loads(path.read_text()))
    return conversations


def _export_library_report(
    source: Path, destination: Path, user_dir: Path, asset_links: dict[str, str]
) -> None:
    """Render a standalone Deep Research report and preserve its source data."""
    data = json.loads(source.read_text())
    registry = CitationRegistry()
    blocks = [f"# {data.get('title', 'Deep Research')}"]
    report = _build_deep_research_message(
        {}, {"widget_state": json.dumps(data.get("widget_state", {}))}, user_dir
    )
    if report is not None:
        blocks.append(_format_message(report, registry, asset_links=asset_links))
    blocks.append("## Research activity")
    for activity in data.get("activity_messages", []):
        message = _process_message_content(
            activity,
            activity.get("author", {}).get("role", "tool"),
            activity.get("metadata", {}),
            user_dir,
        )
        if message is not None:
            blocks.append(_format_message(message, registry, asset_links=asset_links))
    blocks.append("## Source searches")
    blocks.append(_format_export_data(data.get("source_searches", [])))
    if definitions := registry.format_definitions():
        blocks.append(definitions)
    blocks.extend(["## Export data", _format_export_data(data)])
    blocks.append(_format_asset_links(data, asset_links))
    destination.write_text("\n\n".join(blocks) + "\n")


def _library_asset_extension(source: Path, record: dict[str, Any]) -> str:
    """Recover a library asset's extension without trusting exported filenames."""
    extension = record.get("file_extension")
    if isinstance(extension, str) and re.fullmatch(r"[A-Za-z0-9]+", extension):
        return f".{extension.lower()}"
    if image_extension := _dat_image_extension(source):
        return image_extension
    if record.get("mime_type") == "application/json":
        return ".json"
    return source.suffix


def _export_library(
    input_dir: Path, output_dir: Path, user_dir: Path
) -> dict[str, str]:
    """Copy library assets and render standalone Deep Research reports."""
    input_root = input_dir.resolve()
    output_root = output_dir.resolve()
    library_path = input_dir.joinpath("library_files.json")
    records = json.loads(library_path.read_text()) if library_path.is_file() else []
    records_by_id = {record["file_id"]: record for record in records}
    asset_links: dict[str, str] = {}
    library_dir = output_dir.joinpath("library")
    library_dir.mkdir(exist_ok=True)
    lines = ["# File library"]
    for source in sorted(input_dir.rglob("*")):
        if not source.is_file() or source.suffix in {".json", ".html"}:
            continue
        source_path = source.resolve()
        if source_path.is_relative_to(output_root) or not source_path.is_relative_to(
            input_root
        ):
            continue
        relative = source.relative_to(input_dir)
        destination = library_dir.joinpath(relative)
        record = records_by_id.get(source.stem, {})
        if source.suffix == ".dat":
            destination = destination.with_suffix(
                _library_asset_extension(source, record)
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        link = destination.relative_to(output_dir).as_posix()
        asset_links[source.stem] = link
        asset_links[relative.as_posix()] = link
        library_id = record.get("id")
        library_id = (
            library_id.get("id") if isinstance(library_id, dict) else library_id
        )
        if isinstance(library_id, str):
            asset_links[library_id] = link
        lines.append(f"- [{source.name}]({link})")
    report_asset_links = {
        key: Path(link).relative_to("library").as_posix()
        for key, link in asset_links.items()
    }
    for record in records:
        if record.get("library_artifact_type") == "deep_research_report":
            link = asset_links.get(record["file_id"])
            if link:
                source = input_dir.joinpath(f"{record['file_id']}.dat")
                report_path = output_dir.joinpath(link).with_suffix(".md")
                _export_library_report(
                    source, report_path, user_dir, report_asset_links
                )
                report_link = report_path.relative_to(output_dir).as_posix()
                lines.append(f"- [Deep Research report]({report_link})")
    for record in records:
        label = record.get("file_name", record["file_id"])
        link = asset_links.get(record["file_id"])
        lines.append(
            f"\n## {label}\n\n"
            + (f"[File]({link})" if link else "File not included in the export.")
            + f"\n\n{_format_export_data(record)}"
        )
    output_dir.joinpath("library.md").write_text("\n".join(lines) + "\n")
    return asset_links


def _export_metadata(input_dir: Path, output_dir: Path) -> None:
    """Preserve account settings, manifests and other supplementary JSON files."""
    input_root = input_dir.resolve()
    output_root = output_dir.resolve()
    for source in sorted(input_dir.rglob("*.json")):
        relative = source.relative_to(input_dir)
        if relative == Path("ads.json") or (
            source.parent == input_dir
            and (
                source.name == "conversations.json"
                or source.name.startswith("conversations-")
            )
        ):
            continue
        source_path = source.resolve()
        if source_path.is_relative_to(output_root) or not source_path.is_relative_to(
            input_root
        ):
            continue
        data = json.loads(source.read_text())
        destination = output_dir.joinpath("metadata", relative).with_suffix(".md")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            f"# {relative.as_posix()}\n\n{_format_export_data(data)}\n"
        )


def main() -> None:
    """Convert ChatGPT conversation exports to Markdown files.

    Read conversations and supplementary export files, preserving all fields
    alongside readable messages, file attachments and library reports.
    """
    parser = build_argument_parser("chatgpt.com")
    args = parser.parse_args(namespace=Args())

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level, format="[%(levelname)-8s] %(message)s")

    if args.input_dir.resolve().is_relative_to(args.output_dir.resolve()):
        parser.error("output directory must not contain the input directory")
    conversations = _load_conversations(args.input_dir)

    logger.info("Loaded %d conversations", len(conversations))

    user_dir = _get_user_dir(args.input_dir)
    logger.info("Found user directory: %s", user_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    asset_links = _export_library(args.input_dir, args.output_dir, user_dir)
    _export_metadata(args.input_dir, args.output_dir)

    for conversation in conversations:
        conversation_id = conversation.get("conversation_id") or conversation.get(
            "id", "unknown"
        )
        if Path(conversation_id).name != conversation_id or conversation_id in {
            ".",
            "..",
        }:
            parser.error("conversation identifier must be a filename")
        output_file = args.output_dir.joinpath(
            conversation_filename(conversation.get("create_time"), conversation_id)
        )
        md_content, images = _convert_to_markdown(
            conversation, user_dir, output_file.stem, asset_links
        )
        output_file.write_text(md_content)

        if images:
            _copy_conversation_images(
                output_file.stem, images, args.output_dir, user_dir
            )

    logger.info("Export complete: %d exported", len(conversations))
