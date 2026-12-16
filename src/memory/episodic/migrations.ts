import type { Migration } from "../../storage/sqlite/index.js";
import { tableHasColumn } from "../../storage/sqlite/migrations-utils.js";

export const episodicMigrations = [
  {
    id: 1,
    name: "episodic_baseline",
    up: (db) => {
      db.exec(`
        CREATE TABLE episode_stats (
          episode_id TEXT PRIMARY KEY,
          retrieval_count INTEGER NOT NULL DEFAULT 0,
          use_count INTEGER NOT NULL DEFAULT 0,
          last_retrieved INTEGER,
          win_rate REAL NOT NULL DEFAULT 0,
          tier TEXT NOT NULL DEFAULT 'T1',
          promoted_at INTEGER NOT NULL,
          promoted_from TEXT,
          gist TEXT,
          gist_generated_at INTEGER,
          last_decayed_at INTEGER,
          archived INTEGER NOT NULL DEFAULT 0,
          valence_mean REAL NOT NULL DEFAULT 0,
          heat_multiplier REAL NOT NULL DEFAULT 1
        );
        CREATE TABLE episode_index (
          episode_id TEXT PRIMARY KEY,
          audience_entity_id TEXT,
          origin_audience_entity_ids TEXT NOT NULL DEFAULT '[]',
          shared INTEGER NOT NULL DEFAULT 1 CHECK (shared IN (0, 1)),
          start_time INTEGER NOT NULL,
          end_time INTEGER NOT NULL,
          created_at INTEGER NOT NULL,
          updated_at INTEGER NOT NULL,
          retrieval_count INTEGER NOT NULL DEFAULT 0,
          win_rate REAL NOT NULL DEFAULT 0,
          last_retrieved INTEGER,
          tier TEXT NOT NULL DEFAULT 'T1',
          archived INTEGER NOT NULL DEFAULT 0 CHECK (archived IN (0, 1)),
          heat_multiplier REAL NOT NULL DEFAULT 1,
          heat_score REAL NOT NULL DEFAULT 0,
          FOREIGN KEY (episode_id) REFERENCES episode_stats(episode_id) ON DELETE CASCADE
        );
        CREATE INDEX idx_episode_index_audience_heat
          ON episode_index (audience_entity_id, heat_score DESC, updated_at DESC, episode_id DESC)
          WHERE archived = 0;
        CREATE INDEX idx_episode_index_audience_recent
          ON episode_index (audience_entity_id, updated_at DESC, episode_id DESC)
          WHERE archived = 0;
        CREATE INDEX idx_episode_index_audience_retrieved
          ON episode_index (audience_entity_id, last_retrieved DESC, updated_at DESC, episode_id DESC)
          WHERE archived = 0;
        CREATE INDEX idx_episode_index_heat
          ON episode_index (heat_score DESC, updated_at DESC, episode_id DESC)
          WHERE archived = 0;
        CREATE INDEX idx_episode_index_recent
          ON episode_index (updated_at DESC, episode_id DESC)
          WHERE archived = 0;
        CREATE INDEX idx_episode_index_shared_heat
          ON episode_index (shared, heat_score DESC, updated_at DESC, episode_id DESC)
          WHERE archived = 0;
        CREATE INDEX idx_episode_index_shared_recent
          ON episode_index (shared, updated_at DESC, episode_id DESC)
          WHERE archived = 0;
        CREATE INDEX idx_episode_index_time_end
          ON episode_index (end_time, updated_at DESC, episode_id DESC)
          WHERE archived = 0;
        CREATE INDEX idx_episode_index_time_start
          ON episode_index (start_time, updated_at DESC, episode_id DESC)
          WHERE archived = 0;
        CREATE TABLE episode_participants (
          episode_id TEXT NOT NULL,
          term TEXT NOT NULL,
          value TEXT NOT NULL,
          PRIMARY KEY (episode_id, term, value),
          FOREIGN KEY (episode_id) REFERENCES episode_index(episode_id) ON DELETE CASCADE
        );
        CREATE INDEX idx_episode_participants_term
          ON episode_participants (term, episode_id);
        CREATE TABLE episode_tags (
          episode_id TEXT NOT NULL,
          term TEXT NOT NULL,
          value TEXT NOT NULL,
          PRIMARY KEY (episode_id, term, value),
          FOREIGN KEY (episode_id) REFERENCES episode_index(episode_id) ON DELETE CASCADE
        );
        CREATE INDEX idx_episode_tags_term
          ON episode_tags (term, episode_id);
        CREATE TABLE episode_index_metadata (
          key TEXT PRIMARY KEY,
          value TEXT NOT NULL
        );
      `);
    },
  },
  {
    id: 2,
    name: "episode_origin_audiences",
    up: (db) => {
      if (!tableHasColumn(db, "episode_index", "origin_audience_entity_ids")) {
        db.exec(`
          ALTER TABLE episode_index
          ADD COLUMN origin_audience_entity_ids TEXT NOT NULL DEFAULT '[]';
        `);
      }
    },
  },
  {
    id: 3,
    name: "episode_consolidation_families",
    up: (db) => {
      if (!tableHasColumn(db, "episode_index", "episode_kind")) {
        db.exec(`
          ALTER TABLE episode_index
          ADD COLUMN episode_kind TEXT NOT NULL DEFAULT 'raw'
            CHECK (episode_kind IN ('raw', 'consolidation_version'));
        `);
      }

      if (!tableHasColumn(db, "episode_index", "consolidation_family_id")) {
        db.exec(`
          ALTER TABLE episode_index
          ADD COLUMN consolidation_family_id TEXT;
        `);
      }

      if (!tableHasColumn(db, "episode_index", "consolidation_coverage_hash")) {
        db.exec(`
          ALTER TABLE episode_index
          ADD COLUMN consolidation_coverage_hash TEXT;
        `);
      }

      db.exec(`
        CREATE TABLE IF NOT EXISTS consolidation_families (
          family_id TEXT PRIMARY KEY,
          current_version_episode_id TEXT NOT NULL,
          coverage_hash TEXT NOT NULL,
          policy_version INTEGER NOT NULL,
          created_at INTEGER NOT NULL,
          updated_at INTEGER NOT NULL,
          FOREIGN KEY (current_version_episode_id)
            REFERENCES episode_stats(episode_id)
            ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_consolidation_families_current_version
          ON consolidation_families (current_version_episode_id);

        CREATE TABLE IF NOT EXISTS consolidation_members (
          family_id TEXT NOT NULL,
          raw_episode_id TEXT NOT NULL,
          source_stream_ids_json TEXT NOT NULL,
          added_by_version_episode_id TEXT NOT NULL,
          UNIQUE (family_id, raw_episode_id),
          FOREIGN KEY (family_id)
            REFERENCES consolidation_families(family_id)
            ON DELETE CASCADE,
          FOREIGN KEY (raw_episode_id)
            REFERENCES episode_stats(episode_id)
            ON DELETE CASCADE,
          FOREIGN KEY (added_by_version_episode_id)
            REFERENCES episode_stats(episode_id)
            ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_consolidation_members_raw_episode
          ON consolidation_members (raw_episode_id);
      `);
    },
  },
  {
    id: 4,
    name: "episode_source_stream_ids",
    up: (db) => {
      if (!tableHasColumn(db, "episode_index", "source_stream_ids")) {
        db.exec(`
          ALTER TABLE episode_index
          ADD COLUMN source_stream_ids TEXT NOT NULL DEFAULT '[]';
        `);
      }

      db.exec("DELETE FROM episode_index_metadata WHERE key = 'lance_backfilled_at'");
    },
  },
  {
    id: 5,
    name: "episode_recent_by_event_end",
    // idx_episode_index_recent stays: the build before this one forces it by name, so that build
    // still runs against a migrated bank.
    up: (db) => {
      db.exec(`
        DROP INDEX IF EXISTS idx_episode_index_time_end;
        CREATE INDEX idx_episode_index_time_end
          ON episode_index (end_time DESC, episode_id DESC)
          WHERE archived = 0;
      `);
    },
  },
] as const satisfies readonly Migration[];
