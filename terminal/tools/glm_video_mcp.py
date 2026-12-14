#!/usr/bin/env python3
"""watch_video: an MCP server (stdio, standard library only) that has GLM-5.3 Flash on a PolyStrata server watch a
video and answer a question about it.

Why: opencode 2.5.1 sends video attachments only to Gemini routes, so a model behind an OpenAI-compatible provider
never sees them.  The tool sends the video to /v1/chat/completions as a video_url part itself and returns the answer as
text.

Settings (environment):
  GLM_VIDEO_URL      base URL of the server              (default http://127.0.0.1:8000/v1)
  GLM_VIDEO_MODEL    model id                            (default: the first one /v1/models lists)
  GLM_VIDEO_API_KEY  bearer token, if the server has one
  GLM_VIDEO_TIMEOUT  seconds to wait for an answer       (default 900)

A local file goes to the server as its path when the server runs on this computer (nothing is copied), otherwise as a
data: URL; an http(s) URL is passed through for the server to fetch.
"""
import base64
import ipaddress
import json
import mimetypes
import os
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request

PROTOCOL = "2025-06-18"
BASE = os.environ.get("GLM_VIDEO_URL", "http://127.0.0.1:8000/v1").rstrip("/")
API_KEY = os.environ.get("GLM_VIDEO_API_KEY", "")
TIMEOUT = float(os.environ.get("GLM_VIDEO_TIMEOUT", "900") or 900)
DATA_URL_MAX = 180 << 20        # the server reads at most 256 MiB of body; base64 adds a third
VIDEO_EXT = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".flv", ".wmv", ".mpg", ".mpeg", ".ts", ".3gp", ".gif"}

TOOL = {
    "name": "watch_video",
    "description": (
        "Watch a video file (or http(s) video URL) with the GLM-5.3 vision model and answer a question about it. "
        "You cannot see videos yourself: call this whenever the user refers to a video. Frames are sampled at `fps` "
        "(default 2) and each sampled second is labelled with its time, so ask about timing, order of events, "
        "on-screen text, UI states, etc. Ask a specific question; the answer is all you will learn about the video."),
    "inputSchema": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Video file path (absolute, or relative to the working "
                                                      "directory) or an http(s) URL."},
            "question": {"type": "string", "description": "What to find out. Default: a detailed, time-stamped "
                                                          "description of the video."},
            "fps": {"type": "number", "description": "Frames sampled per second (0.1-30, default 2). Lower it for "
                                                     "long videos, raise it for fast action."},
            "max_frames": {"type": "integer", "description": "Upper bound on sampled frames (2-2048, default 256)."},
            "max_tokens": {"type": "integer", "description": "Longest answer, in tokens (default 4096)."},
        },
        "required": ["path"],
    },
}

DEFAULT_QUESTION = ("Describe this video in detail: the setting, what happens in order with timestamps (seconds), any "
                    "text visible on screen, and anything unusual.")


def log(msg):
    print(f"glm_video_mcp: {msg}", file=sys.stderr, flush=True)


def _local_addresses():
    addrs = {"127.0.0.1", "::1"}
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None):
            addrs.add(info[4][0])
    except OSError:
        pass
    try:                                    # the address a route out uses (gethostname often gives only 127.0.1.1)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            addrs.add(s.getsockname()[0])
    except OSError:
        pass
    return addrs


def server_is_local():
    host = urllib.parse.urlsplit(BASE).hostname or ""
    if host == "localhost":
        return True
    try:
        ips = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except OSError:
        return False
    if any(ipaddress.ip_address(ip.split("%")[0]).is_loopback for ip in ips):
        return True
    if ips & _local_addresses():
        return True
    try:                                    # an address of this computer can be bound; another's cannot
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind((next(iter(ips)), 0))
        return True
    except (OSError, StopIteration, ValueError):
        return False


def request(path, body=None, timeout=10.0):
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers=headers, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        try:
            detail = json.loads(detail)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        raise RuntimeError(f"the server refused it (HTTP {e.code}): {detail}") from None
    except (urllib.error.URLError, OSError) as e:
        raise RuntimeError(f"could not reach {BASE}: {getattr(e, 'reason', e)}") from None


_model = os.environ.get("GLM_VIDEO_MODEL", "")


def model_id():
    global _model
    if not _model:
        data = request("/models").get("data") or []
        if not data:
            raise RuntimeError(f"{BASE}/models lists no model (is it still loading?)")
        _model = data[0]["id"]
    return _model


def video_source(path):
    if path.startswith(("http://", "https://")):
        return path
    if path.startswith("file://"):
        path = urllib.parse.unquote(path[7:])
    full = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(full):
        raise ValueError(f"no such file: {full}")
    ext = os.path.splitext(full)[1].lower()
    if ext and ext not in VIDEO_EXT:
        log(f"{full}: {ext} is not a usual video extension; sending it anyway")
    if server_is_local():
        return full
    size = os.path.getsize(full)
    if size > DATA_URL_MAX:
        raise ValueError(f"{full} is {size >> 20} MiB; a remote server takes at most {DATA_URL_MAX >> 20} MiB "
                         "(put it on an http server and pass the URL, or run this tool on the server's computer)")
    mime = mimetypes.guess_type(full)[0] or "video/mp4"
    with open(full, "rb") as f:
        return f"data:{mime};base64,{base64.b64encode(f.read()).decode()}"


def watch_video(args):
    path = str(args.get("path") or "").strip()
    if not path:
        raise ValueError("path is required")
    question = str(args.get("question") or "").strip() or DEFAULT_QUESTION
    part = {"type": "video_url", "video_url": {"url": video_source(path)}}
    if args.get("fps") is not None:
        fps = float(args["fps"])
        if not 0 < fps <= 30:
            raise ValueError("fps must be above 0 and at most 30")
        part["video_url"]["fps"] = fps
    if args.get("max_frames") is not None:
        part["video_url"]["max_frames"] = max(2, min(2048, int(args["max_frames"])))
    body = {"model": model_id(), "stream": False, "max_tokens": int(args.get("max_tokens") or 4096),
            "messages": [{"role": "user", "content": [part, {"type": "text", "text": question}]}]}
    log(f"watch_video {path!r} -> {BASE}")
    reply = request("/chat/completions", body, timeout=TIMEOUT)
    choice = (reply.get("choices") or [{}])[0]
    text = ((choice.get("message") or {}).get("content") or "").strip()
    if not text:
        raise RuntimeError(f"the model gave no answer (finish_reason {choice.get('finish_reason')!r})")
    if choice.get("finish_reason") == "length":
        text += "\n\n[cut off at max_tokens]"
    return text


def handle(msg):
    method, mid = msg.get("method"), msg.get("id")
    if method == "initialize":
        version = (msg.get("params") or {}).get("protocolVersion") or PROTOCOL
        return {"protocolVersion": version, "capabilities": {"tools": {}},
                "serverInfo": {"name": "glm-video", "version": "1.0.0"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [TOOL]}
    if method == "tools/call":
        params = msg.get("params") or {}
        if params.get("name") != TOOL["name"]:
            raise LookupError(f"unknown tool {params.get('name')!r}")
        try:
            return {"content": [{"type": "text", "text": watch_video(params.get("arguments") or {})}]}
        except (ValueError, RuntimeError, TypeError) as e:
            return {"content": [{"type": "text", "text": f"watch_video failed: {e}"}], "isError": True}
    if mid is None:                         # a notification (initialized, cancelled, ...): no reply
        return None
    raise LookupError(f"method not found: {method}")


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            out = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            if "method" not in msg:         # a reply to a request we never send
                continue
            try:
                result = handle(msg)
                if msg.get("id") is None:
                    continue
                out = {"jsonrpc": "2.0", "id": msg["id"], "result": result}
            except LookupError as e:
                out = {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32601, "message": str(e)}}
            except Exception as e:          # never let one call end the server
                log(f"error: {e!r}")
                out = {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32603, "message": str(e)}}
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
