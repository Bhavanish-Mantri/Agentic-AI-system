"""Webpage retrieval and clean text extraction tool using requests and BeautifulSoup."""

from __future__ import annotations

from urllib.parse import urlparse
import ipaddress
import socket

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from models.schemas import ToolResult

MAX_EXTRACTED_CHARS = 2500


def validate_public_web_url(url: str) -> str | None:
    """Return an error message when a URL cannot safely be fetched."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "Unsupported or malformed URL. Must start with http:// or https://."
    if parsed.username or parsed.password:
        return "Credentials are not allowed in webpage URLs."

    hostname = parsed.hostname
    if not hostname:
        return "Unsupported or malformed URL. A hostname is required."

    try:
        if hostname.lower() in {"localhost", "localhost.localdomain"} or hostname.lower().endswith(".localhost"):
            return "Local or private network addresses are not allowed."

        addresses = []
        try:
            addresses = [
                ipaddress.ip_address(address[4][0])
                for address in socket.getaddrinfo(hostname, parsed.port)
            ]
        except (socket.gaierror, OSError, ValueError):
            try:
                addresses = [ipaddress.ip_address(hostname)]
            except ValueError:
                return f"Could not resolve hostname '{hostname}'."

        if not addresses:
            return f"Could not resolve hostname '{hostname}'."
        if any(not address.is_global for address in addresses):
            return "Local or private network addresses are not allowed."
    except ValueError:
        return "Unsupported or malformed hostname."

    return None


class WebReaderInput(BaseModel):
    """Validated input schema for webpage content extraction."""

    url: str = Field(..., min_length=8, description="Full HTTP or HTTPS URL of the webpage to read.")


def run_web_reader(url: str, timeout: int = 15, max_chars: int = MAX_EXTRACTED_CHARS) -> ToolResult:
    """Fetch a webpage and extract its title and main readable text."""
    try:
        validated = WebReaderInput(url=url.strip())
    except Exception as exc:
        return ToolResult(
            tool_name="web_reader",
            success=False,
            error=f"Invalid URL input: {exc}",
            error_type="validation_error",
        )

    parsed = urlparse(validated.url)
    url_error = validate_public_web_url(validated.url)
    if url_error:
        return ToolResult(
            tool_name="web_reader",
            success=False,
            error=f"{url_error} URL: '{validated.url}'.",
            error_type="validation_error",
        )

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
        )
    }

    current_url = validated.url
    response = None
    for _ in range(3):
        url_error = validate_public_web_url(current_url)
        if url_error:
            return ToolResult(
                tool_name="web_reader",
                success=False,
                error=f"{url_error} URL: '{current_url}'.",
                error_type="validation_error",
            )
        try:
            response = requests.get(
                current_url,
                headers=headers,
                timeout=timeout,
                allow_redirects=False,
            )
        except requests.Timeout:
            return ToolResult(
                tool_name="web_reader",
                success=False,
                error=f"Timed out after {timeout}s while fetching '{current_url}'.",
                error_type="timeout",
            )
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else "unknown"
            return ToolResult(
                tool_name="web_reader",
                success=False,
                error=f"HTTP error {status_code} while fetching '{current_url}'.",
                error_type="http_error",
                metadata={"status_code": status_code},
            )
        except requests.RequestException as exc:
            return ToolResult(
                tool_name="web_reader",
                success=False,
                error=f"Network error while fetching '{current_url}': {exc}",
                error_type="network_error",
            )

        status_code = getattr(response, "status_code", 0)
        if isinstance(status_code, int) and 300 <= status_code < 400:
            location = response.headers.get("Location")
            if not location:
                return ToolResult(
                    tool_name="web_reader",
                    success=False,
                    error=f"Redirect from '{current_url}' had no valid destination.",
                    error_type="redirect_error",
                )
            current_url = requests.compat.urljoin(current_url, location)
            continue

        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else "unknown"
            return ToolResult(
                tool_name="web_reader",
                success=False,
                error=f"HTTP error {status_code} while fetching '{current_url}'.",
                error_type="http_error",
                metadata={"status_code": status_code},
            )
        break
    else:
        return ToolResult(
            tool_name="web_reader",
            success=False,
            error=f"Too many redirects while fetching '{validated.url}'.",
            error_type="redirect_error",
        )

    content_type = response.headers.get("Content-Type", "")
    if "text/html" not in content_type and "text/plain" not in content_type and "xhtml" not in content_type:
        return ToolResult(
            tool_name="web_reader",
            success=False,
            error=f"Unsupported content type '{content_type}' at '{validated.url}'.",
            error_type="unsupported_content",
        )

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
        tag.decompose()

    title = soup.title.get_text(strip=True) if soup.title else validated.url
    lines = [line.strip() for line in soup.get_text(separator="\n").splitlines()]
    non_empty_lines = [line for line in lines if line]
    extracted_text = "\n".join(non_empty_lines)

    if not extracted_text:
        return ToolResult(
            tool_name="web_reader",
            success=False,
            error=f"Page '{validated.url}' returned no readable text content.",
            error_type="empty_result",
        )

    truncated = len(extracted_text) > max_chars
    if truncated:
        extracted_text = extracted_text[:max_chars] + "\n...[truncated]"

    return ToolResult(
        tool_name="web_reader",
        success=True,
        data={
            "url": validated.url,
            "title": title,
            "content": extracted_text,
        },
        metadata={"char_count": len(extracted_text), "truncated": truncated},
    )


def create_web_reader_tool(timeout: int = 15) -> StructuredTool:
    """Build a LangChain StructuredTool for reading webpages."""

    def _read(url: str) -> str:
        return run_web_reader(url=url, timeout=timeout).model_dump_json()

    return StructuredTool.from_function(
        func=_read,
        name="web_reader",
        description=(
            "Fetch and extract the full readable text from a specific HTTP/HTTPS webpage URL. "
            "Use this to read details from promising URLs returned by web_search."
        ),
        args_schema=WebReaderInput,
    )
