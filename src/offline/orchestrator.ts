import type { SerializedEmbeddingPreparer } from "../embeddings/serialized.js";
import { performance } from "node:perf_hooks";

import { StreamWriter } from "../stream/index.js";
import { runInProviderCallScope } from "../tracing/provider-call-trace.js";
import { createMaintenanceRunId, type MaintenanceRunId } from "../util/ids.js";
import { BorgError } from "../util/errors.js";

import type { AuditLog } from "./audit-log.js";
import { maintenancePlanSchema, type MaintenancePlan } from "./plan-file.js";
import type { MaintenanceCadence } from "./scheduler.js";
import {
  MAX_OFFLINE_ERROR_DETAILS,
  MAX_OFFLINE_ERROR_MESSAGE_LENGTH,
  offlineProcessError,
} from "./process-errors.js";
import {
  type OfflineContext,
  type OfflineProcess,
  type OfflineProcessError,
  type OfflineProcessName,
  type OfflineResult,
  type OrchestratorResult,
} from "./types.js";

export type MaintenanceOrchestratorOptions = {
  prepareSerializedEmbeddings?: SerializedEmbeddingPreparer;
  baseContext: Omit<OfflineContext, "runId" | "streamWriter" | "auditLog">;
  auditLog: AuditLog;
  createStreamWriter: () => StreamWriter;
  processRegistry: Record<OfflineProcessName, OfflineProcess>;
};

export type MaintenanceRunOptions = {
  cadence?: MaintenanceCadence;
  runId?: MaintenanceRunId;
  processes: OfflineProcess[];
  afterRun?: (result: OrchestratorResult) => Promise<void>;
  opts?: {
    dryRun?: boolean;
    budget?: number;
    processOverrides?: Partial<
      Record<
        OfflineProcessName,
        {
          dryRun?: boolean;
          budget?: number;
          params?: Record<string, unknown>;
        }
      >
    >;
  };
};

function traceErrorDetails(errors: readonly OfflineProcessError[]) {
  return errors.slice(0, MAX_OFFLINE_ERROR_DETAILS).map((error) => ({
    message: error.message.slice(0, MAX_OFFLINE_ERROR_MESSAGE_LENGTH),
    ...(error.code === undefined ? {} : { code: error.code }),
    ...(error.target_type === undefined ? {} : { target_type: error.target_type }),
    ...(error.target_id === undefined ? {} : { target_id: error.target_id }),
  }));
}

export class MaintenanceOrchestrator {
  private operationQueue: Promise<void> = Promise.resolve();
  private activePassStartedAt: number | null = null;
  private activePassCadence: MaintenanceCadence | null = null;

  constructor(private readonly options: MaintenanceOrchestratorOptions) {}

  getActivePassStartedAt(): number | null {
    return this.activePassStartedAt;
  }

  getActivePassCadence(): MaintenanceCadence | null {
    return this.activePassCadence;
  }

  private async runExclusive<T>(
    operation: () => Promise<T>,
    cadence: MaintenanceCadence | null = null,
  ): Promise<T> {
    const previous = this.operationQueue;
    let release: () => void = () => {};

    this.operationQueue = new Promise<void>((resolve) => {
      release = resolve;
    });

    await previous;

    this.activePassStartedAt = this.options.baseContext.clock.now();
    this.activePassCadence = cadence;
    try {
      return await operation();
    } finally {
      this.activePassStartedAt = null;
      this.activePassCadence = null;
      release();
    }
  }

  private createContext(
    runId: ReturnType<typeof createMaintenanceRunId>,
    streamWriter: StreamWriter,
  ) {
    return {
      ...this.options.baseContext,
      runId,
      auditLog: this.options.auditLog,
      streamWriter,
    } satisfies OfflineContext;
  }

  private createFailureResult(
    processName: OfflineProcessName,
    dryRun: boolean,
    error: unknown,
  ): OfflineResult {
    const borgError = error instanceof BorgError ? error : undefined;

    return {
      process: processName,
      dryRun,
      changes: [],
      tokens_used:
        error instanceof Error && "tokens_used" in error && typeof error.tokens_used === "number"
          ? error.tokens_used
          : 0,
      errors: [offlineProcessError(processName, error, { code: borgError?.code })],
      budget_exhausted: borgError?.code === "OFFLINE_BUDGET_EXCEEDED",
    };
  }

  private summarizeResults(
    runId: ReturnType<typeof createMaintenanceRunId>,
    results: OfflineResult[],
  ) {
    return {
      run_id: runId,
      dryRun: results.every((result) => result.dryRun),
      results,
      changes: results.flatMap((result) => result.changes),
      tokens_used: results.reduce((sum, result) => sum + result.tokens_used, 0),
      errors: results.flatMap((result) => result.errors),
    } satisfies OrchestratorResult;
  }

  private emitProcessCompleted(input: {
    context: OfflineContext;
    result: OfflineResult;
    durationMs: number;
  }): void {
    if (input.context.tracer?.enabled !== true) {
      return;
    }

    const stats = input.result.candidate_stats ?? {
      proposed: input.result.changes.length,
      accepted: input.result.changes.length,
      rejected: input.result.errors.length,
    };
    const notes = [
      ...(input.result.notes ?? []),
      ...(stats.truncated === undefined ? [] : [`candidate_cap_truncated:${stats.truncated}`]),
    ];

    input.context.tracer.emit("offline_process.completed", {
      turnId: input.context.runId,
      process_name: input.result.process,
      phase: "apply",
      candidates_proposed: stats.proposed,
      candidates_accepted: stats.accepted,
      candidates_rejected: stats.rejected,
      ...(stats.truncated === undefined
        ? {}
        : {
            candidates_truncated: stats.truncated,
          }),
      ...(notes.length === 0 ? {} : { notes }),
      errors: input.result.errors.length,
      error_details: traceErrorDetails(input.result.errors),
      tokens_used: input.result.tokens_used,
      budget_exhausted: input.result.budget_exhausted,
      duration_ms: Math.round(input.durationMs),
    });
  }

  private async planUnlocked(
    input: MaintenanceRunOptions,
    runId: MaintenanceRunId,
  ): Promise<MaintenancePlan> {
    const streamWriter = this.options.createStreamWriter();

    try {
      const plans = [];

      for (const process of input.processes) {
        const override = input.opts?.processOverrides?.[process.name];
        const context = this.createContext(runId, streamWriter);
        const startedAt = performance.now();

        if (context.tracer?.enabled === true) {
          context.tracer.emit("offline_process.started", {
            turnId: runId,
            process_name: process.name,
            phase: "plan",
          });
        }

        let succeeded = false;
        try {
          const plan = await process.plan(context, {
            dryRun: override?.dryRun ?? input.opts?.dryRun,
            budget: override?.budget ?? input.opts?.budget,
            params: override?.params,
          });
          plans.push(plan);
          succeeded = true;
        } finally {
          if (context.tracer?.enabled === true) {
            context.tracer.emit("offline_process.completed", {
              turnId: runId,
              process_name: process.name,
              phase: "plan",
              candidates_proposed: 0,
              candidates_accepted: 0,
              candidates_rejected: 0,
              errors: succeeded ? 0 : 1,
              error_details: [],
              tokens_used: 0,
              budget_exhausted: false,
              duration_ms: Math.round(performance.now() - startedAt),
            });
          }
        }
      }

      return maintenancePlanSchema.parse({
        kind: "borg_maintenance_plan",
        version: 2,
        run_id: runId,
        created_at: this.options.baseContext.clock.now(),
        processes: plans,
      });
    } finally {
      streamWriter.close();
    }
  }

  async plan(input: MaintenanceRunOptions): Promise<MaintenancePlan> {
    return this.runExclusive(() => {
      const runId = input.runId ?? createMaintenanceRunId();
      return runInProviderCallScope({ turnId: runId }, () => this.planUnlocked(input, runId));
    }, input.cadence);
  }

  private previewWithRunId(rawPlan: MaintenancePlan, runId: MaintenanceRunId): OrchestratorResult {
    const plan = maintenancePlanSchema.parse(rawPlan);
    const results = plan.processes.map((processPlan) => {
      const process = this.options.processRegistry[processPlan.process];
      return process.preview(processPlan);
    });

    return this.summarizeResults(runId, results);
  }

  preview(rawPlan: MaintenancePlan): OrchestratorResult {
    const plan = maintenancePlanSchema.parse(rawPlan);
    return this.previewWithRunId(plan, plan.run_id);
  }

  private async applyUnlocked(
    rawPlan: MaintenancePlan,
    runId: MaintenanceRunId,
  ): Promise<OrchestratorResult> {
    const plan = maintenancePlanSchema.parse(
      this.options.prepareSerializedEmbeddings
        ? await this.options.prepareSerializedEmbeddings(rawPlan)
        : rawPlan,
    );
    const streamWriter = this.options.createStreamWriter();
    const results: OfflineResult[] = [];

    try {
      for (const processPlan of plan.processes) {
        const process = this.options.processRegistry[processPlan.process];
        const context = this.createContext(runId, streamWriter);
        const startedAt = performance.now();
        let result: OfflineResult | null = null;

        if (context.tracer?.enabled === true) {
          context.tracer.emit("offline_process.started", {
            turnId: runId,
            process_name: process.name,
            phase: "apply",
          });
        }

        try {
          result = await process.apply(context, processPlan);
        } catch (error) {
          result = this.createFailureResult(process.name, false, error);
        } finally {
          if (result !== null) {
            results.push(result);
            this.emitProcessCompleted({
              context,
              result,
              durationMs: performance.now() - startedAt,
            });
          }
          await context.reviewQueueRepository.flushEnqueueHooks();
        }
      }

      const output = this.summarizeResults(runId, results);
      const budgetExhaustedProcesses = results
        .filter((result) => result.budget_exhausted)
        .map((result) => result.process);
      const processNotes = results.flatMap((result) =>
        (result.notes ?? []).map((note) => `${result.process}: ${note}`),
      );

      await streamWriter.append({
        kind: "dream_report",
        content: {
          run_id: output.run_id,
          processes: results.map((result) => result.process),
          dry_run: output.dryRun,
          planned_at: plan.created_at,
          changes: output.changes.length,
          tokens_used: output.tokens_used,
          errors: output.errors,
          budget_exhausted_processes: budgetExhaustedProcesses,
          notes:
            budgetExhaustedProcesses.length === 0
              ? processNotes
              : [...processNotes, `Budget exhausted: ${budgetExhaustedProcesses.join(", ")}`],
        },
      });

      return output;
    } finally {
      streamWriter.close();
    }
  }

  async apply(rawPlan: MaintenancePlan): Promise<OrchestratorResult> {
    const plan = maintenancePlanSchema.parse(rawPlan);
    return this.runExclusive(() =>
      runInProviderCallScope({ turnId: plan.run_id }, () => this.applyUnlocked(plan, plan.run_id)),
    );
  }

  async runMechanicalMaintenance<T>(
    operation: () => Promise<T>,
    cadence?: MaintenanceCadence,
  ): Promise<T> {
    return this.runExclusive(operation, cadence);
  }

  async run(input: MaintenanceRunOptions): Promise<OrchestratorResult> {
    return this.runExclusive(() => {
      const runId = input.runId ?? createMaintenanceRunId();
      return runInProviderCallScope({ turnId: runId }, async () => {
        const plan = await this.planUnlocked(input, runId);
        const result =
          input.opts?.dryRun === true
            ? this.previewWithRunId(plan, runId)
            : await this.applyUnlocked(plan, runId);
        await input.afterRun?.(result);
        return result;
      });
    }, input.cadence);
  }
}
