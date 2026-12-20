export interface SseFrame {
  event: string;
  data: string;
}

/** Incremental SSE frame parser that tolerates split UTF-8 chunks and CRLF input. */
export class SseParser {
  private buffer = "";
  private eventName = "";
  private dataLines: string[] = [];

  push(chunk: string, final = false): SseFrame[] {
    this.buffer += chunk;
    const frames: SseFrame[] = [];

    while (true) {
      let lineEnd = -1;
      for (let index = 0; index < this.buffer.length; index += 1) {
        if (this.buffer[index] === "\n" || this.buffer[index] === "\r") {
          if (this.buffer[index] === "\r" && index === this.buffer.length - 1 && !final) break;
          lineEnd = index;
          break;
        }
      }
      if (lineEnd < 0) break;

      const line = this.buffer.slice(0, lineEnd);
      const delimiterLength =
        this.buffer[lineEnd] === "\r" && this.buffer[lineEnd + 1] === "\n" ? 2 : 1;
      this.buffer = this.buffer.slice(lineEnd + delimiterLength);
      this.processLine(line, frames);
    }

    if (final) {
      if (this.buffer) this.processLine(this.buffer, frames);
      this.buffer = "";
      this.dispatch(frames);
    }
    return frames;
  }

  private processLine(line: string, frames: SseFrame[]) {
    if (line === "") {
      this.dispatch(frames);
      return;
    }
    if (line.startsWith(":")) return;

    const separator = line.indexOf(":");
    const field = separator < 0 ? line : line.slice(0, separator);
    let value = separator < 0 ? "" : line.slice(separator + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") this.eventName = value;
    if (field === "data") this.dataLines.push(value);
  }

  private dispatch(frames: SseFrame[]) {
    if (this.dataLines.length) {
      frames.push({ event: this.eventName || "message", data: this.dataLines.join("\n") });
    }
    this.eventName = "";
    this.dataLines = [];
  }
}

export async function consumeSseResponse(
  response: Response,
  onFrame: (frame: SseFrame) => void,
  signal?: AbortSignal,
) {
  if (!response.body) throw new Error("The progress stream did not include a response body.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  const parser = new SseParser();

  try {
    while (true) {
      if (signal?.aborted) throw new DOMException("Stream cancelled.", "AbortError");
      const { value, done } = await reader.read();
      if (done) break;
      for (const frame of parser.push(decoder.decode(value, { stream: true }))) onFrame(frame);
    }
    for (const frame of parser.push(decoder.decode(), true)) onFrame(frame);
  } finally {
    reader.releaseLock();
  }
}
