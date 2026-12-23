import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, expect, it } from "vitest";

const readTool = "tool.stream.get";
const calls = ["toolu_first", "toolu_second"].map((id) => ({
  type: "tool_use",
  id,
  name: readTool,
  input: {},
}));
const results = calls.map(({ id }) => ({ type: "tool_result", tool_use_id: id, content: "{}" }));
const counter = {
  type: "text",
  text: "Tool round 1 of 5 is complete, leaving up to 4 more rounds.",
};
const terminalNotice = {
  type: "text",
  text: "The tool rounds for this step are used up. Only a terminal emission call is accepted in the next response.",
};
const invalidExchange =
  "Message 1 after the original messages is not part of a completed tool exchange";
const tempDirectories: string[] = [];

afterEach(() => {
  for (const directory of tempDirectories.splice(0)) {
    rmSync(directory, { recursive: true, force: true });
  }
});

it.each([
  {
    name: "preserves trailing text",
    content: [...results, counter, terminalNotice],
    status: 0,
    output: "[2] user: tool_result,tool_result,text,text",
  },
  {
    name: "rejects reordered results",
    content: [...results.toReversed(), counter],
    status: 1,
    output: invalidExchange,
  },
  {
    name: "rejects text before the last result",
    content: [results[0], counter, results[1]],
    status: 1,
    output: invalidExchange,
  },
])("$name in a dry run", ({ content, status, output }) => {
  const directory = mkdtempSync(join(tmpdir(), "borg-finalizer-retry-probe-"));
  tempDirectories.push(directory);
  const traceFile = join(directory, "trace.json");
  writeFileSync(
    traceFile,
    JSON.stringify({
      event: "llm_call.started",
      model: "test-model",
      prompt: {
        system: null,
        messages: [
          { role: "user", content: [{ type: "text", text: "Read two notes." }] },
          { role: "assistant", content: calls },
          { role: "user", content },
        ],
        tools: [readTool, "EmitAnswer"].map((name) => ({ name, inputSchema: { type: "object" } })),
      },
    }),
  );

  const probe = spawnSync(
    process.execPath,
    [
      "--import",
      "tsx",
      "scripts/finalizer-retry-transcript-probe.ts",
      "--trace-event",
      traceFile,
      "--original-message-count",
      "1",
      "--dry",
    ],
    { env: {}, encoding: "utf8", timeout: 10_000 },
  );

  expect(probe.status, probe.stderr).toBe(status);
  expect(status === 0 ? probe.stdout : probe.stderr).toContain(output);
});
