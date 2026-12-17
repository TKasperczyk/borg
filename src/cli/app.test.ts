import { mkdtempSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";

import { afterEach, describe, expect, it } from "vitest";

import { Borg } from "../borg.js";
import { DEFAULT_CONFIG } from "../config/index.js";
import type { EmbeddingClient } from "../embeddings/index.js";
import { FakeLLMClient } from "../llm/test-support/fake-client.js";
import { EntityRepository } from "../memory/commitments/index.js";
import { LanceDbStore } from "../storage/lancedb/index.js";
import { openDatabase } from "../storage/sqlite/index.js";
import { EpisodicRepository, createEpisodesTableSchema } from "../memory/episodic/repository.js";
import { maintenancePlanSchema } from "../offline/index.js";
import { AuditLog, ReverserRegistry } from "../offline/audit-log.js";
import { registerConsolidationRelabelReverser } from "../offline/consolidator/relabel.js";
import { createEpisodeFixture, createTestConfig } from "../offline/test-support.js";
import { FixedClock } from "../util/clock.js";
import { createConsolidationFamilyId, type EntityId } from "../util/ids.js";
import { readJsonFile, writeFileAtomic, writeJsonFileAtomic } from "../util/atomic-write.js";
import { createMigrations as createBorgMigrations } from "../borg/storage-setup.js";
import { seedTestEmbeddingProfile } from "../test-support/embedding-profile.js";
import { runCli } from "./app.js";

const CONSOLIDATION_TOOL_NAME = "EmitConsolidation";
const EPISODE_TOOL_NAME = "EmitEpisodeCandidates";

class ScriptedEmbeddingClient implements EmbeddingClient {
  readonly profile = { model: "fake-embed", dimensions: 4 };
  async embed(text: string): Promise<Float32Array> {
    return this.vector(text);
  }

  async embedBatch(texts: readonly string[]): Promise<Float32Array[]> {
    return texts.map((text) => this.vector(text));
  }

  private vector(text: string): Float32Array {
    if (/atlas|pnpm|deploy/i.test(text)) {
      return Float32Array.from([1, 0, 0, 0]);
    }

    return Float32Array.from([0, 1, 0, 0]);
  }
}

function createOutputBuffer() {
  let value = "";

  return {
    stream: {
      write(chunk: string) {
        value += chunk;
        return true;
      },
    },
    read() {
      return value;
    },
  };
}

function createCliTempDir(tempDirs: string[]): string {
  const tempDir = mkdtempSync(join(tmpdir(), "borg-"));
  tempDirs.push(tempDir);
  seedTestEmbeddingProfile(tempDir);
  writeJsonFileAtomic(join(tempDir, "config.json"), {
    embedding: {
      dims: 4,
      model: "fake-embed",
    },
  });
  return tempDir;
}

function openTestBorg(
  tempDir: string,
  llm = new FakeLLMClient(),
  options: { perceptionLlmEnabled?: boolean } = {},
) {
  return Borg.open({
    config: createTestConfig({
      dataDir: tempDir,
      perception: {
        llmEnabled: options.perceptionLlmEnabled ?? false,
      },
      ...(options.perceptionLlmEnabled === true
        ? {
            affective: {
              llmEnabled: false,
            },
          }
        : {}),
      embedding: {
        baseUrl: "http://localhost:1234/v1",
        apiKey: "test",
        model: "fake-embed",
        dims: 4,
      },
      anthropic: {
        auth: "api-key",
        apiKey: "test",
        models: {
          cognition: "sonnet",
          background: "haiku",
          extraction: "haiku",
        },
      },
      offline: DEFAULT_CONFIG.offline,
    }),
    clock: new FixedClock(1_000),
    embeddingDimensions: 4,
    embeddingClient: new ScriptedEmbeddingClient(),
    llmClient: llm,
    liveExtraction: false,
  });
}

describe("cli", () => {
  const tempDirs: string[] = [];

  afterEach(() => {
    while (tempDirs.length > 0) {
      rmSync(tempDirs.pop() as string, { recursive: true, force: true });
    }
  });

  it("prints the version", async () => {
    const stdout = createOutputBuffer();
    const stderr = createOutputBuffer();

    const exitCode = await runCli(["node", "borg", "version"], {
      stdout: stdout.stream,
      stderr: stderr.stream,
    });

    expect(exitCode).toBe(0);
    expect(stdout.read()).toContain("borg 0.1.0");
    expect(stderr.read()).toBe("");
  });

  it("inspects a trace JSONL file", async () => {
    const tempDir = createCliTempDir(tempDirs);
    const tracePath = join(tempDir, "trace.jsonl");
    writeFileAtomic(
      tracePath,
      [
        JSON.stringify({
          ts: 1_000,
          turnId: "turn_a",
          event: "perception.started",
          inputCharCount: 12,
        }),
        JSON.stringify({
          ts: 1_001,
          turnId: "turn_a",
          event: "llm_call.started",
          label: "s2_planner",
          prompt: {
            system: "large prompt",
          },
        }),
        JSON.stringify({
          ts: 1_002,
          turnId: "turn_a",
          event: "extraction.actions.completed",
        }),
        JSON.stringify({
          ts: 1_003,
          turnId: "turn_a",
          event: "review_resolver.completed",
        }),
        "",
      ].join("\n"),
    );
    const stdout = createOutputBuffer();
    const stderr = createOutputBuffer();

    const exitCode = await runCli(["node", "borg", "trace", "inspect", tracePath], {
      stdout: stdout.stream,
      stderr: stderr.stream,
    });

    expect(exitCode).toBe(0);
    expect(stdout.read()).toContain("turn turn_a");
    expect(stdout.read()).toContain("perception.started");
    expect(stdout.read()).toContain("llm_call.started");
    expect(stdout.read()).toContain("extraction.actions.completed");
    expect(stdout.read()).toContain("review_resolver.completed");
    expect(stdout.read()).toContain("[collapsed; use --full]");
    expect(stderr.read()).toBe("");
  });

  it("shows redacted config", async () => {
    const tempDir = createCliTempDir(tempDirs);

    const stdout = createOutputBuffer();
    const stderr = createOutputBuffer();

    const exitCode = await runCli(["node", "borg", "config", "show"], {
      stdout: stdout.stream,
      stderr: stderr.stream,
      dataDir: tempDir,
      env: {
        ANTHROPIC_API_KEY: "secret",
      },
    });

    expect(exitCode).toBe(0);
    expect(JSON.parse(stdout.read())).toMatchObject({
      dataDir: tempDir,
      anthropic: {
        apiKey: "[REDACTED]",
      },
    });
    expect(stderr.read()).toBe("");
  });

  it("reports oauth auth status from a mocked shared credentials file", async () => {
    const tempDir = createCliTempDir(tempDirs);
    const credentialsPath = join(tempDir, "claude-credentials.json");

    writeJsonFileAtomic(credentialsPath, {
      claudeAiOauth: {
        accessToken: "oauth-access-token",
        refreshToken: "oauth-refresh-token",
        expiresAt: Date.now() + 4 * 60 * 60_000,
      },
    });

    const stdout = createOutputBuffer();
    const stderr = createOutputBuffer();

    const exitCode = await runCli(["node", "borg", "auth", "status"], {
      stdout: stdout.stream,
      stderr: stderr.stream,
      dataDir: tempDir,
      env: {
        BORG_CLAUDE_CREDENTIALS_PATH: credentialsPath,
      },
    });

    expect(exitCode).toBe(0);
    expect(stdout.read()).toContain("oauth via");
    expect(stdout.read()).toContain("expires in");
    expect(stderr.read()).toBe("");
  });

  it("appends to and tails the stream", async () => {
    const tempDir = createCliTempDir(tempDirs);

    const appendOut = createOutputBuffer();
    const appendErr = createOutputBuffer();

    expect(
      await runCli(
        ["node", "borg", "stream", "append", "--kind", "user_msg", "--content", "hello"],
        {
          stdout: appendOut.stream,
          stderr: appendErr.stream,
          dataDir: tempDir,
        },
      ),
    ).toBe(0);

    const tailOut = createOutputBuffer();
    const tailErr = createOutputBuffer();

    expect(
      await runCli(["node", "borg", "stream", "tail", "--n", "1"], {
        stdout: tailOut.stream,
        stderr: tailErr.stream,
        dataDir: tempDir,
      }),
    ).toBe(0);

    expect(JSON.parse(tailOut.read())).toMatchObject({
      kind: "user_msg",
      content: "hello",
    });
    expect(appendErr.read()).toBe("");
    expect(tailErr.read()).toBe("");
  });

  it("surfaces invalid session ids as clean cli errors", async () => {
    const tempDir = createCliTempDir(tempDirs);

    const stdout = createOutputBuffer();
    const stderr = createOutputBuffer();

    const exitCode = await runCli(
      ["node", "borg", "stream", "tail", "--session", "not-a-session"],
      {
        stdout: stdout.stream,
        stderr: stderr.stream,
        dataDir: tempDir,
      },
    );

    expect(exitCode).toBe(1);
    expect(stderr.read()).toContain("Invalid session id");
  });

  it("shows an episode and manages self-band commands", async () => {
    const tempDir = createCliTempDir(tempDirs);

    const store = new LanceDbStore({
      uri: join(tempDir, "lancedb"),
    });
    const db = openDatabase(join(tempDir, "borg.db"), {
      migrations: createBorgMigrations(),
    });
    const table = await store.openTable({
      name: "episodes",
      schema: createEpisodesTableSchema(4),
    });
    const repo = new EpisodicRepository({
      table,
      db,
    });

    await repo.createEpisode({
      id: "ep_aaaaaaaaaaaaaaaa" as never,
      title: "Planning sync",
      narrative: "A short planning episode.",
      participants: ["team"],
      location: null,
      start_time: 1,
      end_time: 2,
      source_stream_ids: ["strm_aaaaaaaaaaaaaaaa" as never],
      significance: 0.8,
      tags: ["planning"],
      confidence: 0.9,
      lineage: {
        derived_from: [],
        supersedes: [],
      },
      emotional_arc: null,
      embedding: Float32Array.from([1, 0, 0, 0]),
      created_at: 1,
      updated_at: 1,
    });
    db.close();
    await store.close();

    const showOut = createOutputBuffer();
    const showErr = createOutputBuffer();
    const showExit = await runCli(["node", "borg", "episode", "show", "ep_aaaaaaaaaaaaaaaa"], {
      stdout: showOut.stream,
      stderr: showErr.stream,
      dataDir: tempDir,
    });

    expect(showExit).toBe(0);
    expect(JSON.parse(showOut.read())).toMatchObject({
      episode: {
        id: "ep_aaaaaaaaaaaaaaaa",
      },
    });

    const goalAddOut = createOutputBuffer();
    const goalExit = await runCli(
      ["node", "borg", "goal", "add", "--description", "Ship Sprint 2", "--priority", "9"],
      {
        stdout: goalAddOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
      },
    );
    const goal = JSON.parse(goalAddOut.read()) as {
      id: string;
    };

    expect(goalExit).toBe(0);
    expect(goal.id).toMatch(/^goal_/);

    const goalProgressOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "goal", "progress", goal.id, "--note", "Almost there"], {
        stdout: goalProgressOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
      }),
    ).toBe(0);
    expect(JSON.parse(goalProgressOut.read())).toMatchObject({
      id: goal.id,
      progress_notes: "Almost there",
    });

    for (const flags of [
      ["--attempted-unavailable", "--reason", "待ち"],
      [
        "--attempted-unavailable",
        "--reason",
        "待ち",
        "--until",
        "8000000000000",
        "--blocker-goal",
        goal.id,
      ],
      ["--reason", "待ち", "--until", "8000000000000"],
      ["--attempted-unavailable", "--until", "8000000000000"],
    ]) {
      expect(
        await runCli(["node", "borg", "goal", "block", goal.id, ...flags], {
          stdout: createOutputBuffer().stream,
          stderr: createOutputBuffer().stream,
          dataDir: tempDir,
        }),
      ).toBe(1);
    }
    const blockOut = createOutputBuffer();
    expect(
      await runCli(
        [
          "node",
          "borg",
          "goal",
          "block",
          goal.id,
          "--attempted-unavailable",
          "--reason",
          "試行後、時間待ち",
          "--until",
          "8000000000000",
        ],
        {
          stdout: blockOut.stream,
          stderr: createOutputBuffer().stream,
          dataDir: tempDir,
        },
      ),
    ).toBe(0);
    expect(JSON.parse(blockOut.read())).toMatchObject({
      id: goal.id,
      status: "blocked",
      block_history: [
        {
          blocker: { kind: "until", until: 8_000_000_000_000 },
          attempt_status: "attempted_unavailable",
          reason: "試行後、時間待ち",
          disclosure_label: { disclosure_class: "unknown" },
        },
      ],
    });

    const valueAddOut = createOutputBuffer();
    expect(
      await runCli(
        [
          "node",
          "borg",
          "value",
          "add",
          "--label",
          "clarity",
          "--description",
          "Prefer explicit state.",
          "--priority",
          "5",
        ],
        {
          stdout: valueAddOut.stream,
          stderr: createOutputBuffer().stream,
          dataDir: tempDir,
        },
      ),
    ).toBe(0);
    const value = JSON.parse(valueAddOut.read()) as {
      id: string;
    };

    const traitOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "trait", "show"], {
        stdout: traitOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
      }),
    ).toBe(0);
    expect(JSON.parse(traitOut.read())).toEqual([]);

    const affirmOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "value", "affirm", value.id], {
        stdout: affirmOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
      }),
    ).toBe(0);
    expect(JSON.parse(affirmOut.read())).toMatchObject({
      id: value.id,
      affirmed: true,
    });
  });

  it("defaults episode show/search to public-only and exposes explicit audience flags", async () => {
    const tempDir = createCliTempDir(tempDirs);
    const store = new LanceDbStore({
      uri: join(tempDir, "lancedb"),
    });
    const db = openDatabase(join(tempDir, "borg.db"), {
      migrations: createBorgMigrations(),
    });
    const table = await store.openTable({
      name: "episodes",
      schema: createEpisodesTableSchema(4),
    });
    const repo = new EpisodicRepository({
      table,
      db,
    });
    const entities = new EntityRepository({
      db,
    });
    const sam = entities.resolve("Sam");

    await repo.createEpisode({
      id: "ep_publicepisode001" as never,
      title: "Public planning note",
      narrative: "A public planning note.",
      participants: ["team"],
      location: null,
      start_time: 1,
      end_time: 2,
      source_stream_ids: ["strm_publicepisode001" as never],
      significance: 0.8,
      tags: ["planning"],
      confidence: 0.9,
      lineage: {
        derived_from: [],
        supersedes: [],
      },
      emotional_arc: null,
      audience_entity_id: null,
      shared: true,
      embedding: Float32Array.from([1, 0, 0, 0]),
      created_at: 1,
      updated_at: 1,
    });
    await repo.createEpisode({
      id: "ep_scopedepisode001" as never,
      title: "Sam planning note",
      narrative: "A scoped planning note.",
      participants: ["Sam"],
      location: null,
      start_time: 3,
      end_time: 4,
      source_stream_ids: ["strm_scopedepisode001" as never],
      significance: 0.8,
      tags: ["planning"],
      confidence: 0.9,
      lineage: {
        derived_from: [],
        supersedes: [],
      },
      emotional_arc: null,
      audience_entity_id: sam,
      shared: false,
      embedding: Float32Array.from([1, 0, 0, 0]),
      created_at: 3,
      updated_at: 3,
    });
    db.close();
    await store.close();
    const openBorg = () => openTestBorg(tempDir);

    const defaultSearchOut = createOutputBuffer();
    const defaultSearchErr = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "episode", "search", "planning"], {
        stdout: defaultSearchOut.stream,
        stderr: defaultSearchErr.stream,
        dataDir: tempDir,
        openBorg,
      }),
    ).toBe(0);
    expect(
      (JSON.parse(defaultSearchOut.read()) as Array<{ episode: { id: string } }>).map(
        (item) => item.episode.id,
      ),
    ).toEqual(["ep_publicepisode001"]);
    expect(defaultSearchErr.read()).toBe("");

    const audienceShowOut = createOutputBuffer();
    expect(
      await runCli(
        ["node", "borg", "episode", "show", "ep_scopedepisode001", "--audience", "Sam"],
        {
          stdout: audienceShowOut.stream,
          stderr: createOutputBuffer().stream,
          dataDir: tempDir,
          openBorg,
        },
      ),
    ).toBe(0);
    expect(JSON.parse(audienceShowOut.read())).toMatchObject({
      episode: {
        id: "ep_scopedepisode001",
      },
    });

    const allSearchOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "episode", "search", "planning", "--all"], {
        stdout: allSearchOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
        openBorg,
      }),
    ).toBe(0);
    expect(
      (JSON.parse(allSearchOut.read()) as Array<{ episode: { id: string } }>).map(
        (item) => item.episode.id,
      ),
    ).toContain("ep_scopedepisode001");

    const hiddenShowOut = createOutputBuffer();
    const hiddenShowErr = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "episode", "show", "ep_scopedepisode001"], {
        stdout: hiddenShowOut.stream,
        stderr: hiddenShowErr.stream,
        dataDir: tempDir,
        openBorg,
      }),
    ).toBe(1);
    expect(hiddenShowErr.read()).toContain("Episode not found");
  });

  it("supports entity and until filters on episode search", async () => {
    const tempDir = createCliTempDir(tempDirs);

    const store = new LanceDbStore({
      uri: join(tempDir, "lancedb"),
    });
    const db = openDatabase(join(tempDir, "borg.db"), {
      migrations: createBorgMigrations(),
    });
    const table = await store.openTable({
      name: "episodes",
      schema: createEpisodesTableSchema(4),
    });
    const repo = new EpisodicRepository({
      table,
      db,
      clock: new FixedClock(1_000),
    });

    for (let index = 0; index < 12; index += 1) {
      await repo.createEpisode({
        id: `ep_clientity${String(index).padStart(7, "0")}` as never,
        title: `Decoy ${index}`,
        narrative: "A strong vector match without the entity tag.",
        participants: ["team"],
        location: null,
        start_time: 1 + index,
        end_time: 2 + index,
        source_stream_ids: [`strm_clientity${String(index).padStart(7, "0")}` as never],
        significance: 0.2,
        tags: ["decoy"],
        confidence: 0.9,
        lineage: {
          derived_from: [],
          supersedes: [],
        },
        emotional_arc: null,
        audience_entity_id: null,
        shared: true,
        embedding: Float32Array.from([1, 0, 0, 0]),
        created_at: 1 + index,
        updated_at: 1 + index,
      });
    }

    await repo.createEpisode({
      id: "ep_clientityrescue1" as never,
      title: "Atlas CLI rescue",
      narrative: "This Atlas note should be reachable from the CLI entity filter.",
      participants: ["team"],
      location: null,
      start_time: 500,
      end_time: 600,
      source_stream_ids: ["strm_clientityrescue1" as never],
      significance: 1,
      tags: ["Atlas"],
      confidence: 0.9,
      lineage: {
        derived_from: [],
        supersedes: [],
      },
      emotional_arc: null,
      audience_entity_id: null,
      shared: true,
      embedding: Float32Array.from([0, 1, 0, 0]),
      created_at: 500,
      updated_at: 1_000,
    });
    repo.updateStats("ep_clientityrescue1" as never, {
      retrieval_count: 12,
      win_rate: 0.9,
      last_retrieved: 999,
    });
    db.close();
    await store.close();

    const stdout = createOutputBuffer();
    const stderr = createOutputBuffer();
    expect(
      await runCli(
        [
          "node",
          "borg",
          "episode",
          "search",
          "deploy",
          "--entities",
          "atlas",
          "--since",
          "0",
          "--until",
          "now",
        ],
        {
          stdout: stdout.stream,
          stderr: stderr.stream,
          dataDir: tempDir,
          openBorg: () => openTestBorg(tempDir),
        },
      ),
    ).toBe(0);
    expect(
      (JSON.parse(stdout.read()) as Array<{ episode: { id: string } }>).map(
        (item) => item.episode.id,
      ),
    ).toContain("ep_clientityrescue1");
    expect(stderr.read()).toBe("");
  });

  it("manages autobiographical periods, growth markers, and open questions", async () => {
    const tempDir = createCliTempDir(tempDirs);

    const store = new LanceDbStore({
      uri: join(tempDir, "lancedb"),
    });
    const db = openDatabase(join(tempDir, "borg.db"), {
      migrations: createBorgMigrations(),
    });
    const table = await store.openTable({
      name: "episodes",
      schema: createEpisodesTableSchema(4),
    });
    const repo = new EpisodicRepository({
      table,
      db,
    });
    await repo.createEpisode({
      id: "ep_cccccccccccccccc" as never,
      title: "Atlas note",
      narrative: "A short Atlas episode.",
      participants: ["team"],
      location: null,
      start_time: 1,
      end_time: 2,
      source_stream_ids: ["strm_cccccccccccccccc" as never],
      significance: 0.8,
      tags: ["atlas"],
      confidence: 0.9,
      lineage: {
        derived_from: [],
        supersedes: [],
      },
      emotional_arc: null,
      embedding: Float32Array.from([1, 0, 0, 0]),
      created_at: 1,
      updated_at: 1,
    });
    db.close();
    await store.close();

    const periodOut = createOutputBuffer();
    expect(
      await runCli(
        ["node", "borg", "period", "open", "2026-Q2", "--narrative", "Manual period note."],
        {
          stdout: periodOut.stream,
          stderr: createOutputBuffer().stream,
          dataDir: tempDir,
        },
      ),
    ).toBe(0);
    const period = JSON.parse(periodOut.read()) as { id: string };

    const growthOut = createOutputBuffer();
    expect(
      await runCli(
        [
          "node",
          "borg",
          "growth",
          "add",
          "understanding",
          "Learned Atlas rollback order",
          "--episode",
          "ep_cccccccccccccccc",
        ],
        {
          stdout: growthOut.stream,
          stderr: createOutputBuffer().stream,
          dataDir: tempDir,
        },
      ),
    ).toBe(0);
    expect(JSON.parse(growthOut.read())).toMatchObject({
      category: "understanding",
    });

    const questionOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "question", "add", "Why does Atlas fail?"], {
        stdout: questionOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
      }),
    ).toBe(0);
    const question = JSON.parse(questionOut.read()) as { id: string };

    const bumpErr = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "question", "bump", question.id, "0.2"], {
        stdout: createOutputBuffer().stream,
        stderr: bumpErr.stream,
        dataDir: tempDir,
      }),
    ).toBe(1);
    expect(bumpErr.read()).toContain("requires identity review");

    const showPeriodOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "period", "show", period.id], {
        stdout: showPeriodOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
      }),
    ).toBe(0);
    expect(JSON.parse(showPeriodOut.read())).toMatchObject({
      id: period.id,
    });
  });

  it("supports associate, ruminate, and narrate dream commands", async () => {
    const tempDir = createCliTempDir(tempDirs);

    const store = new LanceDbStore({
      uri: join(tempDir, "lancedb"),
    });
    const db = openDatabase(join(tempDir, "borg.db"), {
      migrations: createBorgMigrations(),
    });
    const table = await store.openTable({
      name: "episodes",
      schema: createEpisodesTableSchema(4),
    });
    const repo = new EpisodicRepository({
      table,
      db,
    });
    await repo.createEpisode({
      id: "ep_aaaaaaaaaaaaaaaa" as never,
      title: "Atlas rehearsal",
      narrative: "Atlas stabilized after rehearsal.",
      participants: ["team"],
      location: null,
      start_time: 1,
      end_time: 2,
      source_stream_ids: ["strm_aaaaaaaaaaaaaaaa" as never],
      significance: 0.8,
      tags: ["atlas"],
      confidence: 0.9,
      lineage: {
        derived_from: [],
        supersedes: [],
      },
      emotional_arc: null,
      embedding: Float32Array.from([1, 0, 0, 0]),
      created_at: 1,
      updated_at: 1,
    });
    await repo.createEpisode({
      id: "ep_bbbbbbbbbbbbbbbb" as never,
      title: "Atlas follow-up",
      narrative: "Atlas debugging became clearer.",
      participants: ["team"],
      location: null,
      start_time: 2,
      end_time: 3,
      source_stream_ids: ["strm_bbbbbbbbbbbbbbbb" as never],
      significance: 0.8,
      tags: ["atlas"],
      confidence: 0.9,
      lineage: {
        derived_from: [],
        supersedes: [],
      },
      emotional_arc: null,
      embedding: Float32Array.from([1, 0, 0, 0]),
      created_at: 2,
      updated_at: 2,
    });
    db.close();
    await store.close();

    const llm = new FakeLLMClient({
      responses: [
        {
          text: "",
          input_tokens: 30,
          output_tokens: 20,
          stop_reason: "tool_use",
          tool_calls: [
            {
              id: "toolu_associate_cli",
              name: "EmitAssociations",
              input: {
                findings: [],
              },
            },
          ],
        },
        {
          text: "",
          input_tokens: 30,
          output_tokens: 20,
          stop_reason: "tool_use",
          tool_calls: [
            {
              id: "toolu_1",
              name: "EmitRuminatorDecisions",
              input: {
                resolution_note: "Atlas recovered after rehearsal.",
                growth_marker: null,
              },
            },
          ],
        },
        {
          text: "",
          input_tokens: 30,
          output_tokens: 20,
          stop_reason: "tool_use",
          tool_calls: [
            {
              id: "toolu_2",
              name: "EmitSelfNarratorObservations",
              input: {
                observations: [
                  {
                    theme: "atlas debugging",
                    category: "understanding",
                    what_changed: "Atlas debugging became clearer.",
                    before_description: "The failure path was fuzzy.",
                    after_description: "The failure path is clearer now.",
                    confidence: 0.8,
                    evidence_episode_ids: ["ep_aaaaaaaaaaaaaaaa", "ep_bbbbbbbbbbbbbbbb"],
                  },
                ],
              },
            },
          ],
        },
      ],
    });
    const seedBorg = await openTestBorg(tempDir, llm);
    seedBorg.self.openQuestions.add({
      question: "Why does Atlas fail?",
      urgency: 0.8,
      source: "user",
      provenance: { kind: "manual" },
    });
    await seedBorg.close();

    const associateOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "dream", "associate", "--dry-run"], {
        stdout: associateOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
        openBorg: () => openTestBorg(tempDir, llm),
      }),
    ).toBe(0);
    expect(JSON.parse(associateOut.read())).toMatchObject({
      dryRun: true,
    });

    const ruminateOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "dream", "ruminate", "--dry-run", "--max-questions", "1"], {
        stdout: ruminateOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
        openBorg: () => openTestBorg(tempDir, llm),
      }),
    ).toBe(0);
    expect(JSON.parse(ruminateOut.read())).toMatchObject({
      dryRun: true,
    });

    const narrateOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "dream", "narrate", "--dry-run"], {
        stdout: narrateOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
        openBorg: () => openTestBorg(tempDir, llm),
      }),
    ).toBe(0);
    expect(JSON.parse(narrateOut.read())).toMatchObject({
      dryRun: true,
    });
  });

  it("shows and clears working memory", async () => {
    const tempDir = createCliTempDir(tempDirs);

    const showOut = createOutputBuffer();
    const showErr = createOutputBuffer();

    expect(
      await runCli(["node", "borg", "workmem", "show"], {
        stdout: showOut.stream,
        stderr: showErr.stream,
        dataDir: tempDir,
      }),
    ).toBe(0);
    expect(JSON.parse(showOut.read())).toMatchObject({
      session_id: "default" as never,
      turn_counter: 0,
    });
    expect(showErr.read()).toBe("");

    const clearOut = createOutputBuffer();
    const clearErr = createOutputBuffer();

    expect(
      await runCli(["node", "borg", "workmem", "clear"], {
        stdout: clearOut.stream,
        stderr: clearErr.stream,
        dataDir: tempDir,
      }),
    ).toBe(0);
    expect(JSON.parse(clearOut.read())).toEqual({
      session: "default" as never,
      cleared: true,
    });
    expect(clearErr.read()).toBe("");
  });

  it("runs dream maintenance and exposes audit commands", async () => {
    const tempDir = createCliTempDir(tempDirs);

    const store = new LanceDbStore({
      uri: join(tempDir, "lancedb"),
    });
    const db = openDatabase(join(tempDir, "borg.db"), {
      migrations: createBorgMigrations(),
    });
    const table = await store.openTable({
      name: "episodes",
      schema: createEpisodesTableSchema(4),
    });
    const repo = new EpisodicRepository({
      table,
      db,
      clock: new FixedClock(100 * 24 * 60 * 60 * 1_000),
    });

    await repo.createEpisode({
      id: "ep_dddddddddddddddd" as never,
      title: "Archive candidate",
      narrative: "A stale memory with low heat.",
      participants: ["team"],
      location: null,
      start_time: 1,
      end_time: 2,
      source_stream_ids: ["strm_dddddddddddddddd" as never],
      significance: 0.2,
      tags: ["quiet"],
      confidence: 0.8,
      lineage: {
        derived_from: [],
        supersedes: [],
      },
      emotional_arc: null,
      embedding: Float32Array.from([0, 1, 0, 0]),
      created_at: 1,
      updated_at: 1,
    });
    db.close();
    await store.close();

    const dreamOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "dream", "curate"], {
        stdout: dreamOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
      }),
    ).toBe(0);
    const dreamResult = JSON.parse(dreamOut.read()) as {
      run_id: string;
    };
    expect(dreamResult.run_id).toMatch(/^run_/);

    const auditListOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "audit", "list", "--process", "curator"], {
        stdout: auditListOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
      }),
    ).toBe(0);
    const audits = JSON.parse(auditListOut.read()) as Array<{ id: number }>;
    expect(audits.length).toBeGreaterThan(0);

    const auditRevertOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "audit", "revert", String(audits[0]!.id)], {
        stdout: auditRevertOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
      }),
    ).toBe(0);
    expect(JSON.parse(auditRevertOut.read())).toMatchObject({
      id: audits[0]!.id,
    });
  });

  it("plans and applies consolidation and a targeted re-merge through saved dream plans", async () => {
    const tempDir = createCliTempDir(tempDirs);
    const planPath = join(tempDir, "maintenance-plan.json");

    const store = new LanceDbStore({
      uri: join(tempDir, "lancedb"),
    });
    const db = openDatabase(join(tempDir, "borg.db"), {
      migrations: createBorgMigrations(),
    });
    const table = await store.openTable({
      name: "episodes",
      schema: createEpisodesTableSchema(4),
    });
    const repo = new EpisodicRepository({
      table,
      db,
      clock: new FixedClock(10_000),
    });

    await repo.createEpisode({
      id: "ep_aaaaaaaaaaaaaaaa" as never,
      title: "Deploy prep one",
      narrative: "Atlas deploy prep documented the rollback steps.",
      participants: ["team"],
      location: null,
      start_time: 1,
      end_time: 2,
      source_stream_ids: ["strm_aaaaaaaaaaaaaaaa" as never],
      significance: 0.8,
      tags: ["atlas", "deploy"],
      confidence: 0.9,
      lineage: {
        derived_from: [],
        supersedes: [],
      },
      emotional_arc: null,
      embedding: Float32Array.from([1, 0, 0, 0]),
      created_at: 1,
      updated_at: 1,
    });
    await repo.createEpisode({
      id: "ep_bbbbbbbbbbbbbbbb" as never,
      title: "Deploy prep two",
      narrative: "The Atlas deploy checklist repeated the rollback prep.",
      participants: ["team"],
      location: null,
      start_time: 3,
      end_time: 4,
      source_stream_ids: ["strm_bbbbbbbbbbbbbbbb" as never],
      significance: 0.8,
      tags: ["atlas", "deploy"],
      confidence: 0.9,
      lineage: {
        derived_from: [],
        supersedes: [],
      },
      emotional_arc: null,
      embedding: Float32Array.from([0.99, 0, 0, 0]),
      created_at: 3,
      updated_at: 3,
    });
    db.close();
    await store.close();

    const firstTitle = "Merged deploy prep";
    const remergeTitle = "Re-merged deploy prep";
    const remergeNarrative =
      "The original notes documented the deploy checklist and rollback steps.";
    const planningLlm = new FakeLLMClient({
      responses: [firstTitle, remergeTitle].map((title, index) => ({
        text: "",
        input_tokens: 15,
        output_tokens: 10,
        stop_reason: "tool_use",
        tool_calls: [
          {
            id: "toolu_1",
            name: CONSOLIDATION_TOOL_NAME,
            input: {
              title,
              narrative:
                index === 0
                  ? "The deploy prep notes were merged into one grounded summary."
                  : remergeNarrative,
            },
          },
        ],
      })),
    });
    const dryRunOut = createOutputBuffer();
    const planArgs = ["node", "borg", "dream", "consolidate", "--dry-run", "--output", planPath];
    const planOptions = {
      stdout: dryRunOut.stream,
      stderr: createOutputBuffer().stream,
      dataDir: tempDir,
      openBorg: async () => openTestBorg(tempDir, planningLlm),
    };

    expect(await runCli(planArgs, planOptions)).toBe(0);
    expect(planningLlm.requests).toHaveLength(1);
    const [initialPlan] = maintenancePlanSchema.parse(readJsonFile(planPath)).processes;
    if (initialPlan?.process !== "consolidator") throw new Error("Missing consolidator plan");
    const [firstItem] = initialPlan.items;
    const previousId = firstItem!.merged_episode.id;
    const familyId = firstItem!.family_id;
    const sourceIds = firstItem!.source_episode_ids;

    const applyLlm = new FakeLLMClient();
    const applyOut = createOutputBuffer();
    const applyArgs = ["node", "borg", "dream", "apply", "--plan", planPath];
    const applyOptions = {
      stdout: applyOut.stream,
      stderr: createOutputBuffer().stream,
      dataDir: tempDir,
      openBorg: async () => openTestBorg(tempDir, applyLlm),
    };
    expect(await runCli(applyArgs, applyOptions)).toBe(0);
    expect(JSON.parse(applyOut.read())).toMatchObject({
      dryRun: false,
    });

    const remergePreview = createOutputBuffer();
    expect(
      await runCli([...planArgs, "--remerge-families", familyId], {
        ...planOptions,
        stdout: remergePreview.stream,
      }),
    ).toBe(0);
    expect(planningLlm.requests).toHaveLength(2);
    expect(JSON.parse(remergePreview.read())).toMatchObject({
      dryRun: true,
      errors: [],
      changes: [
        {
          targets: { family_id: familyId, previous_current_version_episode_id: previousId },
          preview: {
            source_ids: sourceIds,
            new_raw_episode_ids: [],
            title: remergeTitle,
            narrative: remergeNarrative,
            tokens_used: 25,
          },
        },
      ],
    });

    const remergeApply = createOutputBuffer();
    expect(await runCli(applyArgs, { ...applyOptions, stdout: remergeApply.stream })).toBe(0);
    const applied = JSON.parse(remergeApply.read());
    expect(applied).toMatchObject({
      errors: [],
      changes: [{ targets: { family_id: familyId } }],
    });
    const staleApply = createOutputBuffer();
    expect(await runCli(applyArgs, { ...applyOptions, stdout: staleApply.stream })).toBe(0);
    expect(JSON.parse(staleApply.read())).toMatchObject({
      changes: [],
      errors: [{ code: "CONSOLIDATION_FAMILY_STALE", target_id: familyId }],
    });
    expect(applyLlm.requests).toEqual([]);

    const borg = await openTestBorg(tempDir);
    try {
      const newId = applied.changes[0].targets.new_version_episode_id;
      const getOptions = { crossAudience: true };
      expect(await borg.episodic.get(newId, getOptions)).toMatchObject({
        episode: { title: remergeTitle, consolidation_family_id: familyId },
      });
      expect(await borg.episodic.get(previousId, getOptions)).toBeNull();
      expect(await borg.episodic.inspect(previousId)).toMatchObject({ title: firstTitle });
      for (const id of sourceIds) {
        expect(await borg.episodic.inspect(id)).toMatchObject({ id });
      }
      expect(borg.audit.list({ process: "consolidator" })).toMatchObject([
        {
          action: "consolidate",
          targets: {
            familyId,
            versionEpisodeId: newId,
            previousCurrentVersionEpisodeId: previousId,
          },
          reversal: { familyId, previousCurrentVersionEpisodeId: previousId },
        },
        { action: "consolidate", targets: { familyId, versionEpisodeId: previousId } },
      ]);
    } finally {
      await borg.close();
    }
  });

  it("previews and audits disclosure repairs for current and archived family versions", async () => {
    const tempDir = createCliTempDir(tempDirs);
    const store = new LanceDbStore({ uri: join(tempDir, "lancedb") });
    const db = openDatabase(join(tempDir, "borg.db"), { migrations: createBorgMigrations() });
    const stdout = createOutputBuffer();
    const stderr = createOutputBuffer();
    const args = ["node", "borg", "dream", "relabel-mixed-families", "--data-dir", tempDir];
    const cliOptions = {
      stderr: stderr.stream,
      env: {},
      openBorg: async () => {
        throw new Error("Disclosure repair must not start Borg");
      },
    };

    try {
      const table = await store.openTable({
        name: "episodes",
        schema: createEpisodesTableSchema(4),
      });
      const repo = new EpisodicRepository({ db, table });
      const registry = new ReverserRegistry();
      registerConsolidationRelabelReverser(registry, repo);
      const audit = new AuditLog({ db, registry });
      const entities = new EntityRepository({ db });
      const alice = entities.resolve("Alice");
      const bob = entities.resolve("Bob");

      const seedFamily = async (rawAudiences: readonly EntityId[]) => {
        const familyId = createConsolidationFamilyId();
        const raws = [];
        for (const audience_entity_id of rawAudiences) {
          raws.push(await repo.createEpisode(createEpisodeFixture({ audience_entity_id })));
        }
        const sourceIds = raws.map((raw) => raw.id);
        const coverageHash = "fixture-coverage";
        const createVersion = (origins: EntityId[]) =>
          repo.createEpisode({
            ...createEpisodeFixture({
              origin_audience_entity_ids: origins,
              lineage: { derived_from: sourceIds, supersedes: sourceIds },
            }),
            episode_kind: "consolidation_version",
            consolidation_family_id: familyId,
            consolidation_coverage_hash: coverageHash,
          });
        const previous = await createVersion([rawAudiences[0]!]);
        const current = await createVersion([...new Set(rawAudiences)]);
        repo.createConsolidationFamily({
          familyId,
          currentVersionEpisodeId: current.id,
          coverageHash,
          policyVersion: 1,
          members: raws.map((raw) => ({
            raw_episode_id: raw.id,
            source_stream_ids: raw.source_stream_ids,
            added_by_version_episode_id: current.id,
          })),
        });
        repo.archiveEpisode(previous.id, {
          caller: "test",
          reason: "Preserve a historical version in the fixture",
          process: "episodic-repository",
        });
        return { familyId, versions: [previous, current] };
      };
      const mixed = await seedFamily([alice, bob]);
      await seedFamily([alice, alice]);
      const unknownAccess = {
        audience_entity_id: null,
        origin_audience_entity_ids: [],
        shared: false,
      };
      const expectedVersions = mixed.versions.map(
        ({ id, audience_entity_id, origin_audience_entity_ids, shared }) => ({
          versionEpisodeId: id,
          oldAccess: { audience_entity_id, origin_audience_entity_ids, shared },
          newAccess: unknownAccess,
        }),
      );
      const expectedFamilies = [
        { familyId: mixed.familyId, versions: expect.arrayContaining(expectedVersions) },
      ];
      const readIndex = () =>
        db
          .prepare(
            "SELECT episode_id, audience_entity_id, origin_audience_entity_ids, shared FROM episode_index ORDER BY episode_id",
          )
          .all();
      const originalRows = await repo.listAll();
      const originalIndex = readIndex();

      expect(await runCli(args, { ...cliOptions, stdout: stdout.stream })).toBe(0);
      expect(JSON.parse(stdout.read())).toMatchObject({ dryRun: true, families: expectedFamilies });
      await table.checkoutLatest();
      expect(await repo.listAll()).toEqual(originalRows);
      expect(readIndex()).toEqual(originalIndex);
      expect(audit.list({ process: "consolidator" })).toEqual([]);

      const applyOut = createOutputBuffer();
      expect(await runCli([...args, "--apply"], { ...cliOptions, stdout: applyOut.stream })).toBe(
        0,
      );
      const applied = JSON.parse(applyOut.read());
      expect(applied).toMatchObject({ dryRun: false, families: expectedFamilies });
      await table.checkoutLatest();
      const repairedIds = new Set<string>(mixed.versions.map(({ id }) => id));
      expect(await repo.listAll()).toEqual(
        originalRows.map((row) => (repairedIds.has(row.id) ? { ...row, ...unknownAccess } : row)),
      );
      expect(readIndex()).toEqual(
        originalIndex.map((row) =>
          repairedIds.has(String(row.episode_id))
            ? { ...row, ...unknownAccess, origin_audience_entity_ids: "[]", shared: 0 }
            : row,
        ),
      );
      const records = audit.list({ run_id: applied.runId });
      expect(records).toHaveLength(expectedVersions.length);
      for (const { versionEpisodeId, oldAccess } of expectedVersions) {
        expect(
          records.find(({ targets }) => targets.versionEpisodeId === versionEpisodeId),
        ).toMatchObject({
          action: "relabel-mixed-version",
          reversal: { versionEpisodeId, access: oldAccess },
        });
      }

      const rerunOut = createOutputBuffer();
      expect(await runCli([...args, "--apply"], { ...cliOptions, stdout: rerunOut.stream })).toBe(
        0,
      );
      expect(JSON.parse(rerunOut.read()).families).toEqual([]);
      expect(audit.list({ process: "consolidator" })).toEqual(records);
      for (const { id } of records) await audit.revert(id);
      expect(await repo.listAll()).toEqual(originalRows);
      expect(readIndex()).toEqual(originalIndex);
      expect(stderr.read()).toBe("");
    } finally {
      await store.close();
      db.close();
    }
  });

  it("rejects invalid audit ids on revert", async () => {
    const tempDir = createCliTempDir(tempDirs);

    const stdout = createOutputBuffer();
    const stderr = createOutputBuffer();
    const exitCode = await runCli(["node", "borg", "audit", "revert", "12junk"], {
      stdout: stdout.stream,
      stderr: stderr.stream,
      dataDir: tempDir,
    });

    expect(exitCode).toBe(1);
    expect(stderr.read()).toContain("Invalid audit id: 12junk");
  });

  it("runs a cognitive turn through the cli", async () => {
    const tempDir = createCliTempDir(tempDirs);

    const store = new LanceDbStore({
      uri: join(tempDir, "lancedb"),
    });
    const db = openDatabase(join(tempDir, "borg.db"), {
      migrations: createBorgMigrations(),
    });
    const table = await store.openTable({
      name: "episodes",
      schema: createEpisodesTableSchema(4),
    });
    const repo = new EpisodicRepository({
      table,
      db,
      clock: new FixedClock(1_000),
    });

    await repo.createEpisode({
      id: "ep_aaaaaaaaaaaaaaaa" as never,
      title: "Atlas deploy fix",
      narrative: "Atlas deploys recovered after rerunning pnpm install.",
      participants: ["team"],
      location: null,
      start_time: 1,
      end_time: 2,
      source_stream_ids: ["strm_aaaaaaaaaaaaaaaa" as never],
      significance: 0.8,
      tags: ["atlas", "deploy"],
      confidence: 0.9,
      lineage: {
        derived_from: [],
        supersedes: [],
      },
      emotional_arc: null,
      embedding: Float32Array.from([1, 0, 0, 0]),
      created_at: 1,
      updated_at: 1,
    });
    db.close();
    await store.close();

    const stdout = createOutputBuffer();
    const stderr = createOutputBuffer();
    const llm = new FakeLLMClient({
      responses: [
        {
          text: "",
          input_tokens: 4,
          output_tokens: 2,
          stop_reason: "tool_use",
          tool_calls: [
            {
              id: "toolu_entity_cli",
              name: "EmitEntityExtraction",
              input: { entities: ["Atlas"] },
            },
          ],
        },
        {
          text: "",
          input_tokens: 4,
          output_tokens: 2,
          stop_reason: "tool_use",
          tool_calls: [
            {
              id: "toolu_mode_cli",
              name: "EmitModeDetection",
              input: { mode: "problem_solving", is_operational: false },
            },
          ],
        },
        {
          text: "",
          input_tokens: 4,
          output_tokens: 2,
          stop_reason: "tool_use",
          tool_calls: [
            {
              id: "toolu_temporal_cli",
              name: "EmitTemporalCue",
              input: { has_cue: false },
            },
          ],
        },
        {
          text: "",
          input_tokens: 4,
          output_tokens: 2,
          stop_reason: "tool_use",
          tool_calls: [
            {
              id: "toolu_corrective_cli",
              name: "EmitCorrectivePreference",
              input: {
                classification: "none",
                type: null,
                directive: null,
                directive_source_stream_entry_id: null,
                directive_family: null,
                closure_pressure_relevance: null,
                priority: null,
                confidence: 0,
                supersedes_commitment_id: null,
                retires_commitment_id: null,
                slot_negations: [],
              },
            },
          ],
        },
        {
          text: "",
          input_tokens: 4,
          output_tokens: 2,
          stop_reason: "tool_use",
          tool_calls: [
            {
              id: "toolu_actions_cli",
              name: "EmitActionStates",
              input: { action_states: [] },
            },
          ],
        },
        {
          text: "",
          input_tokens: 4,
          output_tokens: 2,
          stop_reason: "tool_use",
          tool_calls: [
            {
              id: "toolu_goals_cli",
              name: "EmitGoalPromotion",
              input: { promotions: [] },
            },
          ],
        },
        {
          text: "",
          input_tokens: 10,
          output_tokens: 5,
          stop_reason: "tool_use",
          tool_calls: [
            {
              id: "toolu_plan_cli",
              name: "EmitTurnPlan",
              input: {
                uncertainty: "",
                verification_steps: ["check the Atlas deploy assumptions"],
                tensions: [],
                voice_note: "",
                intents: [],
              },
            },
          ],
        },
        {
          text: "",
          input_tokens: 20,
          output_tokens: 10,
          stop_reason: "tool_use",
          tool_calls: [
            {
              id: "toolu_emit_answer_cli",
              name: "EmitAnswer",
              input: {
                text: "Rerun pnpm install, then redeploy Atlas. Next step: redeploy Atlas.",
              },
            },
          ],
        },
        {
          text: "",
          input_tokens: 4,
          output_tokens: 2,
          stop_reason: "tool_use",
          tool_calls: [
            {
              id: "toolu_reflection_cli",
              name: "EmitTurnReflection",
              input: {
                advanced_goals: [],
                procedural_outcomes: [],
                trait_demonstrations: [],
                intent_updates: [],
              },
            },
          ],
        },
      ],
    });

    const exitCode = await runCli(
      ["node", "borg", "turn", "Atlas deploy has a pnpm failure", "--stakes", "high", "--verbose"],
      {
        stdout: stdout.stream,
        stderr: stderr.stream,
        dataDir: tempDir,
        openBorg: async () => openTestBorg(tempDir, llm, { perceptionLlmEnabled: true }),
      },
    );
    const output = stdout.read();
    const errorOutput = stderr.read();

    expect(errorOutput).toBe("");
    expect(exitCode).toBe(0);
    expect(output).toContain("Rerun pnpm install");
    expect(output).toContain("[mode=problem_solving]");
    expect(output).toContain("[path=system_2]");
    expect(output).toContain("ep_aaaaaaaaaaaaaaaa");
  });

  it("prints nothing for suppressed turn output unless verbose", async () => {
    const tempDir = createCliTempDir(tempDirs);
    const stdout = createOutputBuffer();
    const stderr = createOutputBuffer();
    const llm = new FakeLLMClient({
      responses: [
        {
          text: "",
          input_tokens: 8,
          output_tokens: 4,
          stop_reason: "tool_use",
          tool_calls: [
            {
              id: "toolu_plan_cli_suppressed",
              name: "EmitTurnPlan",
              input: {
                uncertainty: "",
                verification_steps: [],
                tensions: [],
                voice_note: "",
                intents: [],
              },
            },
          ],
        },
        {
          text: "",
          input_tokens: 8,
          output_tokens: 4,
          stop_reason: "tool_use",
          tool_calls: [
            {
              id: "toolu_emit_no_output_cli",
              name: "EmitNoOutput",
              input: { reason: "No assistant message is needed." },
            },
          ],
        },
      ],
    });

    expect(
      await runCli(["node", "borg", "turn", "Atlas deploy has a pnpm failure"], {
        stdout: stdout.stream,
        stderr: stderr.stream,
        dataDir: tempDir,
        openBorg: async () => openTestBorg(tempDir, llm),
      }),
    ).toBe(0);

    expect(stdout.read()).toBe("");
    expect(stderr.read()).toBe("");
  });

  it("manages semantic, commitment, and review commands", async () => {
    const tempDir = createCliTempDir(tempDirs);
    const cliOptions = {
      dataDir: tempDir,
      openBorg: async () => openTestBorg(tempDir),
    };

    const addAtlasOut = createOutputBuffer();
    expect(
      await runCli(
        [
          "node",
          "borg",
          "semantic",
          "node",
          "add",
          "--kind",
          "entity",
          "--label",
          "Atlas",
          "--description",
          "Atlas service",
          "--domain",
          " Technology ",
          "--source-episodes",
          "ep_aaaaaaaaaaaaaaaa",
        ],
        {
          stdout: addAtlasOut.stream,
          stderr: createOutputBuffer().stream,
          ...cliOptions,
        },
      ),
    ).toBe(0);
    const atlasNode = JSON.parse(addAtlasOut.read()) as {
      id: string;
    };

    const addRollbackOut = createOutputBuffer();
    expect(
      await runCli(
        [
          "node",
          "borg",
          "semantic",
          "node",
          "add",
          "--kind",
          "concept",
          "--label",
          "Rollback",
          "--description",
          "Rollback plan",
          "--source-episodes",
          "ep_aaaaaaaaaaaaaaaa",
        ],
        {
          stdout: addRollbackOut.stream,
          stderr: createOutputBuffer().stream,
          ...cliOptions,
        },
      ),
    ).toBe(0);
    const rollbackNode = JSON.parse(addRollbackOut.read()) as {
      id: string;
    };

    const showNodeOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "semantic", "node", "show", atlasNode.id], {
        stdout: showNodeOut.stream,
        stderr: createOutputBuffer().stream,
        ...cliOptions,
      }),
    ).toBe(0);
    expect(JSON.parse(showNodeOut.read())).toMatchObject({
      id: atlasNode.id,
      label: "Atlas",
      domain: "technology",
      disclosureLabel: {
        disclosureClass: "unknown",
      },
    });

    const searchNodeOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "semantic", "node", "search", "Atlas"], {
        stdout: searchNodeOut.stream,
        stderr: createOutputBuffer().stream,
        ...cliOptions,
      }),
    ).toBe(0);
    expect(JSON.parse(searchNodeOut.read())).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          node: expect.objectContaining({
            id: atlasNode.id,
            disclosureLabel: expect.objectContaining({
              disclosureClass: "unknown",
            }),
          }),
        }),
      ]),
    );

    const listNodesOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "semantic", "node", "list"], {
        stdout: listNodesOut.stream,
        stderr: createOutputBuffer().stream,
        ...cliOptions,
      }),
    ).toBe(0);
    const listedNodes = JSON.parse(listNodesOut.read());
    expect(listedNodes).toHaveLength(2);
    expect(listedNodes).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          id: atlasNode.id,
          disclosureLabel: expect.objectContaining({
            disclosureClass: "unknown",
          }),
        }),
      ]),
    );

    const addSupportOut = createOutputBuffer();
    expect(
      await runCli(
        [
          "node",
          "borg",
          "semantic",
          "edge",
          "add",
          "--from",
          atlasNode.id,
          "--to",
          rollbackNode.id,
          "--relation",
          "supports",
          "--evidence-episodes",
          "ep_aaaaaaaaaaaaaaaa",
        ],
        {
          stdout: addSupportOut.stream,
          stderr: createOutputBuffer().stream,
          ...cliOptions,
        },
      ),
    ).toBe(0);
    expect(JSON.parse(addSupportOut.read())).toMatchObject({
      relation: "supports",
    });

    const addContradictionOut = createOutputBuffer();
    expect(
      await runCli(
        [
          "node",
          "borg",
          "semantic",
          "edge",
          "add",
          "--from",
          atlasNode.id,
          "--to",
          rollbackNode.id,
          "--relation",
          "contradicts",
          "--evidence-episodes",
          "ep_aaaaaaaaaaaaaaaa",
        ],
        {
          stdout: addContradictionOut.stream,
          stderr: createOutputBuffer().stream,
          ...cliOptions,
        },
      ),
    ).toBe(0);
    expect(JSON.parse(addContradictionOut.read())).toMatchObject({
      relation: "contradicts",
    });

    const listEdgesOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "semantic", "edge", "list", "--from", atlasNode.id], {
        stdout: listEdgesOut.stream,
        stderr: createOutputBuffer().stream,
        ...cliOptions,
      }),
    ).toBe(0);
    const listedEdges = JSON.parse(listEdgesOut.read());
    expect(listedEdges).toHaveLength(2);
    expect(listedEdges).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          disclosureLabel: expect.objectContaining({
            disclosureClass: "unknown",
          }),
        }),
      ]),
    );

    const walkOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "semantic", "walk", atlasNode.id, "--depth", "2"], {
        stdout: walkOut.stream,
        stderr: createOutputBuffer().stream,
        ...cliOptions,
      }),
    ).toBe(0);
    expect(JSON.parse(walkOut.read())).toEqual([
      expect.objectContaining({
        node: expect.objectContaining({
          id: rollbackNode.id,
          disclosureLabel: expect.objectContaining({
            disclosureClass: "unknown",
          }),
        }),
        edgePath: expect.arrayContaining([
          expect.objectContaining({
            disclosureLabel: expect.objectContaining({
              disclosureClass: "unknown",
            }),
          }),
        ]),
      }),
    ]);

    const addCommitmentOut = createOutputBuffer();
    expect(
      await runCli(
        [
          "node",
          "borg",
          "commitment",
          "add",
          "--type",
          "boundary",
          "--kind",
          "boundary",
          "--directive-family",
          "atlas_sam_boundary",
          "--directive",
          "Do not discuss Atlas with Sam",
          "--priority",
          "10",
          "--audience",
          "Sam",
          "--about",
          "Atlas",
        ],
        {
          stdout: addCommitmentOut.stream,
          stderr: createOutputBuffer().stream,
          ...cliOptions,
        },
      ),
    ).toBe(0);
    const commitment = JSON.parse(addCommitmentOut.read()) as {
      id: string;
      kind: string;
    };
    expect(commitment.kind).toBe("boundary");

    const listCommitmentsOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "commitment", "list", "--audience", "Sam"], {
        stdout: listCommitmentsOut.stream,
        stderr: createOutputBuffer().stream,
        ...cliOptions,
      }),
    ).toBe(0);
    expect(JSON.parse(listCommitmentsOut.read())).toEqual([
      expect.objectContaining({
        id: commitment.id,
      }),
    ]);

    const listReviewsOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "review", "list", "--kind", "contradiction"], {
        stdout: listReviewsOut.stream,
        stderr: createOutputBuffer().stream,
        ...cliOptions,
      }),
    ).toBe(0);
    const reviews = JSON.parse(listReviewsOut.read()) as Array<{ id: number }>;
    expect(reviews).toHaveLength(1);

    const resolveReviewOut = createOutputBuffer();
    expect(
      await runCli(
        [
          "node",
          "borg",
          "review",
          "resolve",
          String(reviews[0]!.id),
          "invalidate",
          "--winner-node-id",
          atlasNode.id,
        ],
        {
          stdout: resolveReviewOut.stream,
          stderr: createOutputBuffer().stream,
          ...cliOptions,
        },
      ),
    ).toBe(0);
    expect(JSON.parse(resolveReviewOut.read())).toMatchObject({
      id: reviews[0]!.id,
      resolution: "invalidate",
    });

    const revokeCommitmentOut = createOutputBuffer();
    expect(
      await runCli(
        ["node", "borg", "commitment", "revoke", commitment.id, "--reason", "No longer active"],
        {
          stdout: revokeCommitmentOut.stream,
          stderr: createOutputBuffer().stream,
          ...cliOptions,
        },
      ),
    ).toBe(0);
    expect(JSON.parse(revokeCommitmentOut.read())).toMatchObject({
      id: commitment.id,
    });

    const listCommitmentsAfterOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "commitment", "list", "--audience", "Sam"], {
        stdout: listCommitmentsAfterOut.stream,
        stderr: createOutputBuffer().stream,
        ...cliOptions,
      }),
    ).toBe(0);
    expect(JSON.parse(listCommitmentsAfterOut.read())).toEqual([]);
  });

  it("runs review revalidation with kind, age, and data-dir options", async () => {
    const tempDir = createCliTempDir(tempDirs);
    const stdout = createOutputBuffer();
    const stderr = createOutputBuffer();
    const diagnostics = { "INVALID-CITATION": 1 };
    let receivedDataDir: string | undefined;
    let receivedMaxAgeDays: number | undefined;

    const exitCode = await runCli(
      [
        "node",
        "borg",
        "review",
        "revalidate",
        "--kind",
        "misattribution",
        "--max-age-days",
        "7",
        "--data-dir",
        tempDir,
      ],
      {
        stdout: stdout.stream,
        stderr: stderr.stream,
        openBorg: async (options) => {
          receivedDataDir = options.dataDir;
          return {
            review: {
              async revalidate(revalidateOptions: { maxAgeDays?: number }) {
                receivedMaxAgeDays = revalidateOptions.maxAgeDays;
                return {
                  kind: "misattribution",
                  revalidated: 1,
                  dismissed_as_suppressed: 1,
                  skipped_legacy: 0,
                  unchanged: 0,
                  diagnostics,
                  warnings: ["review 4 skipped: legacy item has no overseer_flag payload"],
                };
              },
            },
            async close() {},
          } as unknown as Borg;
        },
      },
    );

    expect(exitCode).toBe(0);
    expect(receivedDataDir).toBe(tempDir);
    expect(receivedMaxAgeDays).toBe(7);
    expect(stderr.read()).toContain(
      "Warning: review 4 skipped: legacy item has no overseer_flag payload",
    );
    expect(JSON.parse(stdout.read())).toMatchObject({
      revalidated: 1,
      dismissed_as_suppressed: 1,
      diagnostics,
    });
  });

  it("parses semantic as-of flags for edge list and graph walk", async () => {
    const tempDir = createCliTempDir(tempDirs);
    const cliOptions = {
      dataDir: tempDir,
      openBorg: async () => openTestBorg(tempDir),
    };
    const borg = await openTestBorg(tempDir);
    const atlas = await borg.semantic.nodes.add({
      kind: "entity",
      label: "Atlas CLI as-of",
      description: "Atlas service",
      sourceEpisodeIds: ["ep_aaaaaaaaaaaaaaaa" as never],
    });
    const rollback = await borg.semantic.nodes.add({
      kind: "concept",
      label: "Rollback CLI as-of",
      description: "Rollback plan",
      sourceEpisodeIds: ["ep_aaaaaaaaaaaaaaaa" as never],
    });
    const edge = borg.semantic.edges.add({
      from_node_id: atlas.id,
      to_node_id: rollback.id,
      relation: "supports",
      confidence: 0.8,
      evidence_episode_ids: ["ep_aaaaaaaaaaaaaaaa" as never],
      created_at: 1_000,
      last_verified_at: 1_000,
    });
    const borgWithDeps = borg as unknown as {
      deps: {
        semanticEdgeRepository: {
          invalidateEdge: (
            id: typeof edge.id,
            input: { at: number; by_process: "manual" },
          ) => unknown;
        };
      };
    };
    borgWithDeps.deps.semanticEdgeRepository.invalidateEdge(edge.id, {
      at: 1_500,
      by_process: "manual",
    });
    await borg.close();

    const currentOut = createOutputBuffer();
    expect(
      await runCli(
        [
          "node",
          "borg",
          "semantic",
          "edge",
          "list",
          "--from",
          atlas.id,
          "--as-of",
          "1970-01-01T00:00:01.600Z",
        ],
        {
          stdout: currentOut.stream,
          stderr: createOutputBuffer().stream,
          ...cliOptions,
        },
      ),
    ).toBe(0);
    expect(JSON.parse(currentOut.read())).toEqual([]);

    const includeInvalidOut = createOutputBuffer();
    expect(
      await runCli(
        [
          "node",
          "borg",
          "semantic",
          "edge",
          "list",
          "--from",
          atlas.id,
          "--as-of",
          "1600",
          "--include-invalid",
        ],
        {
          stdout: includeInvalidOut.stream,
          stderr: createOutputBuffer().stream,
          ...cliOptions,
        },
      ),
    ).toBe(0);
    expect(JSON.parse(includeInvalidOut.read())).toEqual([
      expect.objectContaining({
        id: edge.id,
      }),
    ]);

    const walkOut = createOutputBuffer();
    expect(
      await runCli(
        ["node", "borg", "semantic", "walk", atlas.id, "--depth", "1", "--as-of", "1250"],
        {
          stdout: walkOut.stream,
          stderr: createOutputBuffer().stream,
          ...cliOptions,
        },
      ),
    ).toBe(0);
    expect(JSON.parse(walkOut.read())).toEqual([
      expect.objectContaining({
        node: expect.objectContaining({
          id: rollback.id,
        }),
      }),
    ]);
  });

  it("invalidates semantic edges through the semantic CLI", async () => {
    const tempDir = createCliTempDir(tempDirs);
    const cliOptions = {
      dataDir: tempDir,
      openBorg: async () => openTestBorg(tempDir),
    };
    const borg = await openTestBorg(tempDir);
    const atlas = await borg.semantic.nodes.add({
      kind: "entity",
      label: "Atlas CLI invalidate",
      description: "Atlas service",
      sourceEpisodeIds: ["ep_aaaaaaaaaaaaaaaa" as never],
    });
    const rollback = await borg.semantic.nodes.add({
      kind: "concept",
      label: "Rollback CLI invalidate",
      description: "Rollback plan",
      sourceEpisodeIds: ["ep_aaaaaaaaaaaaaaaa" as never],
    });
    const edge = borg.semantic.edges.add({
      from_node_id: atlas.id,
      to_node_id: rollback.id,
      relation: "supports",
      confidence: 0.8,
      evidence_episode_ids: ["ep_aaaaaaaaaaaaaaaa" as never],
      created_at: 800,
      last_verified_at: 800,
      valid_from: 800,
    });
    await borg.close();

    const invalidateOut = createOutputBuffer();
    expect(
      await runCli(
        [
          "node",
          "borg",
          "semantic",
          "edge",
          "invalidate",
          edge.id,
          "--at",
          "1970-01-01T00:00:00.900Z",
          "--reason",
          "manual CLI revoke",
        ],
        {
          stdout: invalidateOut.stream,
          stderr: createOutputBuffer().stream,
          ...cliOptions,
        },
      ),
    ).toBe(0);
    expect(JSON.parse(invalidateOut.read())).toEqual(
      expect.objectContaining({
        id: edge.id,
        valid_to: 900,
        invalidated_by_process: "manual",
        invalidated_reason: "manual CLI revoke",
      }),
    );

    const defaultListOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "semantic", "edge", "list", "--from", atlas.id], {
        stdout: defaultListOut.stream,
        stderr: createOutputBuffer().stream,
        ...cliOptions,
      }),
    ).toBe(0);
    expect(JSON.parse(defaultListOut.read())).toEqual([]);

    const includeInvalidOut = createOutputBuffer();
    expect(
      await runCli(
        ["node", "borg", "semantic", "edge", "list", "--from", atlas.id, "--include-invalid"],
        {
          stdout: includeInvalidOut.stream,
          stderr: createOutputBuffer().stream,
          ...cliOptions,
        },
      ),
    ).toBe(0);
    expect(JSON.parse(includeInvalidOut.read())).toEqual([
      expect.objectContaining({
        id: edge.id,
        valid_to: 900,
      }),
    ]);
  });

  it("manages skill, mood, and social commands", async () => {
    const tempDir = createCliTempDir(tempDirs);
    const llm = new FakeLLMClient();
    const borg = await openTestBorg(tempDir, llm);
    const entry = await borg.stream.append({
      kind: "user_msg",
      content: "Rust lifetimes are frustrating.",
    });
    llm.pushResponse({
      text: "",
      input_tokens: 10,
      output_tokens: 10,
      stop_reason: "tool_use",
      tool_calls: [
        {
          id: "toolu_1",
          name: EPISODE_TOOL_NAME,
          input: {
            episodes: [
              {
                title: "Rust lifetime frustration",
                narrative: "The user was frustrated by Rust lifetimes.",
                source_stream_ids: [entry.id],
                participants: ["user"],
                location: null,
                tags: ["rust", "debugging"],
                confidence: 0.8,
                significance: 0.7,
              },
            ],
          },
        },
      ],
    });
    await borg.episodic.extract();
    const [storedEpisode] = (await borg.episodic.list()).items;
    borg.mood.update("default" as never, {
      valence: -0.4,
      arousal: 0.5,
      reason: "seeded",
      provenance: { kind: "system" },
    });
    await borg.close();

    const addSkillOut = createOutputBuffer();
    expect(
      await runCli(
        [
          "node",
          "borg",
          "skill",
          "add",
          "--applies-when",
          "Rust lifetime debugging",
          "--approach",
          "Shrink borrow scopes.",
          "--episode",
          storedEpisode!.id,
        ],
        {
          stdout: addSkillOut.stream,
          stderr: createOutputBuffer().stream,
          dataDir: tempDir,
          openBorg: async () => openTestBorg(tempDir),
        },
      ),
    ).toBe(0);
    const skill = JSON.parse(addSkillOut.read()) as { id: string };

    const showSkillOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "skill", "show", skill.id], {
        stdout: showSkillOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
        openBorg: async () => openTestBorg(tempDir),
      }),
    ).toBe(0);
    expect(JSON.parse(showSkillOut.read())).toMatchObject({
      id: skill.id,
    });

    const moodOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "mood", "current", "--session", "default" as never], {
        stdout: moodOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
        openBorg: async () => openTestBorg(tempDir),
      }),
    ).toBe(0);
    expect(JSON.parse(moodOut.read())).toMatchObject({
      session_id: "default" as never,
    });

    const socialUpsertOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "social", "upsert", "Sam"], {
        stdout: socialUpsertOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
        openBorg: async () => openTestBorg(tempDir),
      }),
    ).toBe(0);

    const socialTrustOut = createOutputBuffer();
    expect(
      await runCli(["node", "borg", "social", "adjust-trust", "Sam", "0.2"], {
        stdout: socialTrustOut.stream,
        stderr: createOutputBuffer().stream,
        dataDir: tempDir,
        openBorg: async () => openTestBorg(tempDir),
      }),
    ).toBe(0);
    expect(JSON.parse(socialTrustOut.read()).trust).toBeGreaterThan(0.5);
  });
});
