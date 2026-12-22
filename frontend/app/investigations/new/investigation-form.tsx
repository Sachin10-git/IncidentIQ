"use client";

import Link from "next/link";
import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  Button,
  ErrorState,
  SelectInput,
  StatusBadge,
  TextArea,
  TextInput,
  type StatusTone,
} from "@/components/ui";
import {
  IncidentApiError,
  startInvestigationStream,
  submitIncident,
  type CreatedIncident,
  type IncidentSubmission,
  type InvestigationProgressEvent,
  type Severity,
} from "@/lib/api/incidents";

interface FormValues {
  title: string;
  description: string;
  severity: Severity | "";
  affectedService: string;
  environment: string;
  applicationVersion: string;
  errorLogs: string;
  deploymentContext: string;
  additionalInvestigationContext: string;
}

type FieldName = keyof FormValues;
type FlowStatus =
  | "form"
  | "submitting"
  | "streaming"
  | "completed"
  | "insufficient_evidence"
  | "failed"
  | "blocked"
  | "interrupted";

interface ProgressEntry {
  key: string;
  event: InvestigationProgressEvent;
}

const initialValues: FormValues = {
  title: "",
  description: "",
  severity: "",
  affectedService: "",
  environment: "",
  applicationVersion: "",
  errorLogs: "",
  deploymentContext: "",
  additionalInvestigationContext: "",
};

const eventLabels: Record<string, string> = {
  investigation_started: "Investigation started",
  context_analysis: "Analyzing incident context",
  evidence_retrieval: "Retrieving evidence",
  evidence_reranking: "Reranking evidence",
  evidence_grading: "Grading evidence",
  query_correction: "Refining evidence search",
  fallback_retrieval: "Broadening evidence retrieval",
  evidence_correlation: "Correlating evidence",
  investigation_generation: "Generating investigation report",
  evidence_verification: "Verifying report claims",
  evidence_abstention: "Assessing evidence sufficiency",
  investigation_completed: "Investigation completed",
  investigation_insufficient_evidence: "Insufficient evidence",
  investigation_failed: "Investigation failed",
};

const terminalStatuses: Record<string, FlowStatus> = {
  investigation_completed: "completed",
  investigation_insufficient_evidence: "insufficient_evidence",
  investigation_failed: "failed",
};

function apiFieldName(field: FieldName) {
  const names: Record<FieldName, string> = {
    title: "title",
    description: "description",
    severity: "severity",
    affectedService: "affected_service",
    environment: "environment",
    applicationVersion: "application_version",
    errorLogs: "error_logs",
    deploymentContext: "deployment_context",
    additionalInvestigationContext: "additional_investigation_context",
  };
  return names[field];
}

const fieldIds: Record<FieldName, string> = {
  title: "incident-title",
  description: "incident-description",
  severity: "incident-severity",
  affectedService: "affected-service",
  environment: "incident-environment",
  applicationVersion: "application-version",
  errorLogs: "error-logs",
  deploymentContext: "deployment-context",
  additionalInvestigationContext: "additional-investigation-context",
};

function validateValues(values: FormValues): Partial<Record<FieldName, string>> {
  const errors: Partial<Record<FieldName, string>> = {};
  const required: Array<[FieldName, string, string]> = [
    ["title", values.title, "Enter an incident title."],
    ["description", values.description, "Describe the incident and its symptoms."],
    ["severity", values.severity, "Select a severity."],
    ["affectedService", values.affectedService, "Enter the affected service."],
    ["environment", values.environment, "Enter the affected environment."],
  ];
  for (const [field, value, message] of required) {
    if (!value.trim()) errors[field] = message;
  }
  if (values.title.length > 200) errors.title = "Use 200 characters or fewer.";
  if (values.description.length > 20_000) {
    errors.description = "Use 20,000 characters or fewer.";
  }
  if (values.affectedService.length > 200) {
    errors.affectedService = "Use 200 characters or fewer.";
  }
  if (values.environment.length > 100) {
    errors.environment = "Use 100 characters or fewer.";
  }
  return errors;
}

function statusPresentation(status: FlowStatus): { label: string; tone: StatusTone } {
  switch (status) {
    case "submitting":
      return { label: "Creating incident", tone: "active" };
    case "streaming":
      return { label: "Investigation in progress", tone: "active" };
    case "completed":
      return { label: "Completed", tone: "success" };
    case "insufficient_evidence":
      return { label: "Insufficient evidence", tone: "caution" };
    case "failed":
      return { label: "Investigation failed", tone: "failure" };
    case "blocked":
      return { label: "Investigation not started", tone: "caution" };
    case "interrupted":
      return { label: "Progress connection interrupted", tone: "caution" };
    default:
      return { label: "Preparing investigation", tone: "neutral" };
  }
}

function eventTone(status?: string): StatusTone {
  if (status === "failed") return "failure";
  if (status === "completed") return "success";
  if (status === "investigating") return "active";
  return "neutral";
}

function formatTimestamp(value: string) {
  const timestamp = new Date(value);
  return Number.isNaN(timestamp.getTime())
    ? value
    : new Intl.DateTimeFormat(undefined, { timeStyle: "medium" }).format(timestamp);
}

function ProgressView({
  incident,
  status,
  events,
  message,
}: {
  incident: CreatedIncident;
  status: FlowStatus;
  events: ProgressEntry[];
  message: string | null;
}) {
  const presentation = statusPresentation(status);
  const runId = [...events].reverse().find((entry) => entry.event.run_id)?.event.run_id;

  return (
    <main aria-labelledby="investigation-progress-title" className="max-w-4xl">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-border pb-5">
        <div>
          <p className="text-label font-semibold uppercase tracking-[0.1em] text-signal-hover">
            Incident created
          </p>
          <h1 id="investigation-progress-title" className="mt-1 text-page font-semibold text-ink">
            Investigation progress
          </h1>
          <p className="mt-2 text-body text-muted">{incident.title}</p>
        </div>
        <StatusBadge tone={presentation.tone} aria-live="polite">
          {presentation.label}
        </StatusBadge>
      </div>

      <dl className="grid gap-2 border-b border-border py-4 text-body sm:grid-cols-2">
        <div>
          <dt className="text-label font-semibold text-muted">Incident ID</dt>
          <dd className="mt-1 break-all font-mono text-label text-ink">{incident.incident_id}</dd>
        </div>
        {runId ? (
          <div>
            <dt className="text-label font-semibold text-muted">Investigation run ID</dt>
            <dd className="mt-1 break-all font-mono text-label text-ink">{runId}</dd>
          </div>
        ) : null}
      </dl>

      {status === "completed" ? (
        <p className="mt-5 border-l-2 border-success bg-success-subtle px-4 py-3 text-body text-ink" role="status">
          The workflow completed. The generated report is persisted with this incident; the investigation workspace is not available yet.
        </p>
      ) : null}
      {status === "insufficient_evidence" ? (
        <p className="mt-5 border-l-2 border-caution bg-caution-subtle px-4 py-3 text-body text-ink" role="status">
          The workflow finished without sufficient evidence. It did not establish a supported investigation result.
        </p>
      ) : null}
      {status === "failed" ? (
        <p className="mt-5 border-l-2 border-failure bg-failure-subtle px-4 py-3 text-body text-ink" role="alert">
          The investigation workflow reported a failure. No root cause is being shown as established.
        </p>
      ) : null}
      {status === "blocked" ? (
        <ErrorState
          title="Investigation was not started here"
          description={message ?? "The API reports that an investigation is already in progress. This form will not start another run."}
        />
      ) : null}
      {status === "interrupted" ? (
        <ErrorState
          title="Progress connection ended"
          description={message ?? "No terminal event was received. The investigation may still be running; this page will not reconnect or start it again."}
        />
      ) : null}

      <div className="mt-7">
        <h2 className="text-section font-semibold text-ink">Workflow events</h2>
        {events.length === 0 ? (
          <p className="mt-3 text-body text-muted" role="status">
            Waiting for the first event from the workflow.
          </p>
        ) : (
          <ol
            aria-label="Actual investigation workflow events, newest last"
            aria-live="polite"
            className="mt-4 grid list-none gap-0 border-l border-border p-0"
          >
            {events.map(({ key, event }) => {
              const eventStatus = event.progress.status;
              return (
                <li key={key} className="relative grid gap-2 pb-5 pl-5 last:pb-0">
                  <span
                    aria-hidden="true"
                    className={`absolute -left-[0.3125rem] top-1.5 h-2.5 w-2.5 rounded-pill border-2 border-surface ${
                      eventTone(eventStatus) === "success"
                        ? "bg-success"
                        : eventTone(eventStatus) === "failure"
                          ? "bg-failure"
                          : eventTone(eventStatus) === "active"
                            ? "bg-signal"
                            : "bg-muted-subtle"
                    }`}
                  />
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-body font-semibold text-ink">
                      {eventLabels[event.event_type] ?? event.event_type.replaceAll("_", " ")}
                    </h3>
                    {eventStatus ? (
                      <StatusBadge tone={eventTone(eventStatus)}>{eventStatus}</StatusBadge>
                    ) : null}
                    {typeof event.progress.correction_count === "number" ? (
                      <span className="text-label text-muted">
                        Corrections: {event.progress.correction_count}
                      </span>
                    ) : null}
                  </div>
                  {event.progress.message ? (
                    <p className="max-w-reading text-body text-muted">{event.progress.message}</p>
                  ) : null}
                  <time dateTime={event.timestamp} className="font-mono text-label text-muted">
                    {formatTimestamp(event.timestamp)}
                  </time>
                </li>
              );
            })}
          </ol>
        )}
      </div>

      <div className="mt-8 border-t border-border pt-5">
        {status === "streaming" || status === "submitting" ? (
          <p className="mb-3 text-label text-muted">
            Leaving this page closes the request or progress connection. This form will not reconnect or start another run automatically.
          </p>
        ) : null}
        <Link
          href="/incidents"
          className="iiq-interactive inline-flex min-h-control items-center justify-center rounded border border-border-strong bg-surface px-4 py-2 text-body font-semibold text-ink no-underline hover:border-muted hover:bg-canvas focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal focus-visible:ring-offset-2"
        >
          Return to incident dashboard
        </Link>
      </div>
    </main>
  );
}

export function InvestigationForm() {
  const [values, setValues] = useState<FormValues>(initialValues);
  const [fieldErrors, setFieldErrors] = useState<Partial<Record<FieldName, string>>>({});
  const [formError, setFormError] = useState<string | null>(null);
  const [submissionUncertain, setSubmissionUncertain] = useState(false);
  const [flowStatus, setFlowStatus] = useState<FlowStatus>("form");
  const [createdIncident, setCreatedIncident] = useState<CreatedIncident | null>(null);
  const [events, setEvents] = useState<ProgressEntry[]>([]);
  const [flowMessage, setFlowMessage] = useState<string | null>(null);
  const submissionStarted = useRef(false);
  const sseStarted = useRef(false);
  const requestController = useRef<AbortController | null>(null);
  const streamController = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      requestController.current?.abort();
      streamController.current?.abort();
    };
  }, []);

  function updateField(field: FieldName, value: string) {
    setValues((current) => ({ ...current, [field]: value }));
    setFieldErrors((current) => ({ ...current, [field]: undefined }));
    setFormError(null);
  }

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (submissionStarted.current || submissionUncertain) return;

    const errors = validateValues(values);
    setFieldErrors(errors);
    setFormError(null);
    const firstInvalidField = (Object.keys(errors) as FieldName[])[0];
    if (firstInvalidField) {
      requestAnimationFrame(() => {
        document.getElementById(fieldIds[firstInvalidField])?.focus();
      });
      return;
    }

    const contextEntries: Array<[string, string]> = [
      ["application_version", values.applicationVersion],
      ["error_logs", values.errorLogs],
      ["deployment_context", values.deploymentContext],
      ["additional_investigation_context", values.additionalInvestigationContext],
    ];
    const additionalContext = Object.fromEntries(
      contextEntries
        .map(([key, value]) => [key, value.trim()] as const)
        .filter(([, value]) => value.length > 0),
    );
    const submission: IncidentSubmission = {
      title: values.title.trim(),
      description: values.description.trim(),
      severity: values.severity as Severity,
      affected_service: values.affectedService.trim(),
      environment: values.environment.trim(),
      additional_context: Object.keys(additionalContext).length ? additionalContext : null,
    };

    submissionStarted.current = true;
    setFlowStatus("submitting");
    const controller = new AbortController();
    requestController.current = controller;

    let incident: CreatedIncident;
    try {
      incident = await submitIncident(submission, controller.signal);
      if (controller.signal.aborted) return;
    } catch (error) {
      if (controller.signal.aborted) return;
      if (error instanceof IncidentApiError && error.status === 422) {
        const mapped: Partial<Record<FieldName, string>> = {};
        for (const [apiField, message] of Object.entries(error.fieldErrors)) {
          const field = (Object.keys(initialValues) as FieldName[]).find(
            (name) => apiFieldName(name) === apiField,
          );
          if (field) mapped[field] = message;
        }
        setFieldErrors(mapped);
        setFormError(error.message);
        submissionStarted.current = false;
        setFlowStatus("form");
        return;
      }

      const definiteClientRejection =
        error instanceof IncidentApiError &&
        error.status !== null &&
        error.status >= 400 &&
        error.status < 500;
      if (definiteClientRejection) submissionStarted.current = false;
      else setSubmissionUncertain(true);
      setFormError(
        error instanceof Error ? error.message : "The incident submission could not be confirmed.",
      );
      setFlowStatus("form");
      return;
    } finally {
      if (requestController.current === controller) requestController.current = null;
    }

    setCreatedIncident(incident);
    setFlowStatus("streaming");
    setEvents([]);
    if (sseStarted.current) {
      setFlowStatus("blocked");
      setFlowMessage("An investigation start request was already made from this form.");
      return;
    }

    // This GET starts execution. Set the guard before making the one request.
    sseStarted.current = true;
    const stream = new AbortController();
    streamController.current = stream;
    let terminalReceived = false;

    try {
      await startInvestigationStream(incident.incident_id, {
        signal: stream.signal,
        onEvent: (progressEvent) => {
          if (progressEvent.incident_id !== incident.incident_id) {
            throw new Error("The progress event did not match the submitted incident.");
          }
          setEvents((current) => [
            ...current,
            {
              key: `${progressEvent.timestamp}-${progressEvent.event_type}-${current.length}`,
              event: progressEvent,
            },
          ]);
          if (progressEvent.run_id) setCreatedIncident((current) => current ?? incident);
          const terminal = terminalStatuses[progressEvent.event_type];
          if (terminal) {
            terminalReceived = true;
            setFlowStatus(terminal);
          }
        },
      });
      if (!stream.signal.aborted && !terminalReceived) {
        setFlowStatus("interrupted");
        setFlowMessage(
          "The progress stream ended before a terminal event arrived. The investigation may still be running; do not start it again.",
        );
      }
    } catch (error) {
      if (stream.signal.aborted) return;
      if (error instanceof IncidentApiError && error.status === 409) {
        setFlowStatus("blocked");
        setFlowMessage(
          "The API reports that an investigation is already in progress for this incident. This form will not retry or start another run.",
        );
      } else if (error instanceof IncidentApiError && error.status === 404) {
        setFlowStatus("blocked");
        setFlowMessage("The created incident could not be found when the investigation was started.");
      } else {
        setFlowStatus("interrupted");
        setFlowMessage(
          error instanceof Error
            ? `${error.message} The form will not reconnect or start another run.`
            : "The progress connection failed. The investigation may still be running; do not start it again.",
        );
      }
    } finally {
      if (streamController.current === stream) streamController.current = null;
    }
  }

  if (createdIncident && flowStatus !== "form" && flowStatus !== "submitting") {
    return (
      <ProgressView
        incident={createdIncident}
        status={flowStatus}
        events={events}
        message={flowMessage}
      />
    );
  }

  const controlsDisabled = flowStatus === "submitting" || submissionUncertain;

  return (
    <main className="max-w-4xl">
      <div className="mb-7 border-b border-border pb-5">
        <p className="text-label font-semibold uppercase tracking-[0.1em] text-signal-hover">
          Incident intake
        </p>
        <h1 className="mt-1 text-page font-semibold tracking-tight text-ink">New Investigation</h1>
        <p className="mt-2 max-w-reading text-body text-muted">
          Describe the production symptoms and provide the context engineers need to investigate them.
        </p>
      </div>

      {formError ? (
        <div className="mb-6">
          <ErrorState
            title={submissionUncertain ? "Submission outcome is unclear" : "Incident was not submitted"}
            description={
              submissionUncertain
                ? `${formError} Check the incident dashboard before attempting another submission.`
                : formError
            }
          />
        </div>
      ) : null}

      <form onSubmit={onSubmit} noValidate aria-busy={flowStatus === "submitting"}>
        <fieldset disabled={controlsDisabled} className="m-0 min-w-0 border-0 p-0">
          <section aria-labelledby="incident-details-heading" className="border-b border-border pb-7">
            <div className="mb-5">
              <h2 id="incident-details-heading" className="text-section font-semibold text-ink">
                Incident details
              </h2>
              <p className="mt-1 text-label text-muted">Required fields are marked with an asterisk.</p>
            </div>
            <div className="grid gap-5 md:grid-cols-2">
              <TextInput
                id="incident-title"
                label="Incident title"
                required
                maxLength={200}
                value={values.title}
                error={fieldErrors.title}
                onChange={(event) => updateField("title", event.target.value)}
                autoComplete="off"
                className="h-control"
              />
              <SelectInput
                id="incident-severity"
                label="Severity"
                required
                value={values.severity}
                error={fieldErrors.severity}
                onChange={(event) => updateField("severity", event.target.value as Severity | "")}
              >
                <option value="">Select severity</option>
                <option value="low">Low</option>
                <option value="medium">Medium</option>
                <option value="high">High</option>
                <option value="critical">Critical</option>
              </SelectInput>
              <TextArea
                id="incident-description"
                label="Description and symptoms"
                required
                maxLength={20_000}
                rows={5}
                value={values.description}
                error={fieldErrors.description}
                hint="Describe what users or systems experience, when it started, and any observable impact."
                onChange={(event) => updateField("description", event.target.value)}
                className="md:col-span-2"
              />
              <TextInput
                id="affected-service"
                label="Affected service"
                required
                maxLength={200}
                value={values.affectedService}
                error={fieldErrors.affectedService}
                hint="Use the service name used by your team or deployment metadata."
                onChange={(event) => updateField("affectedService", event.target.value)}
                autoComplete="organization-title"
              />
              <TextInput
                id="incident-environment"
                label="Environment"
                required
                maxLength={100}
                value={values.environment}
                error={fieldErrors.environment}
                hint="For example: production, staging, or a named cluster."
                onChange={(event) => updateField("environment", event.target.value)}
                autoComplete="off"
              />
            </div>
          </section>

          <section aria-labelledby="technical-context-heading" className="py-7">
            <div className="mb-5">
              <h2 id="technical-context-heading" className="text-section font-semibold text-ink">
                Technical context
              </h2>
              <p className="mt-1 text-label text-muted">
                Optional details are stored with the incident and included in the investigation context where supported.
              </p>
            </div>
            <div className="grid gap-5 md:grid-cols-2">
              <TextInput
                id="application-version"
                label="Application version"
                value={values.applicationVersion}
                hint="Release, build, or package version associated with the incident."
                onChange={(event) => updateField("applicationVersion", event.target.value)}
                autoComplete="off"
              />
              <div className="hidden md:block" aria-hidden="true" />
              <TextArea
                id="error-logs"
                label="Error logs or messages"
                rows={5}
                value={values.errorLogs}
                hint="Paste relevant error text. Remove credentials or unrelated sensitive values before submitting."
                onChange={(event) => updateField("errorLogs", event.target.value)}
                className="font-mono text-label md:col-span-2"
              />
              <TextArea
                id="deployment-context"
                label="Deployment context"
                rows={4}
                value={values.deploymentContext}
                hint="Include release timing, change identifiers, or what changed."
                onChange={(event) => updateField("deploymentContext", event.target.value)}
              />
              <TextArea
                id="additional-investigation-context"
                label="Additional investigation context"
                rows={4}
                value={values.additionalInvestigationContext}
                hint="Add relevant dependencies, recent configuration changes, or investigation constraints."
                onChange={(event) => updateField("additionalInvestigationContext", event.target.value)}
              />
            </div>
          </section>

          <div className="flex flex-col-reverse gap-3 border-t border-border pt-5 sm:flex-row sm:items-center sm:justify-between">
            <Link
              href="/incidents"
              className="text-center text-body font-medium text-muted underline-offset-4 hover:text-ink hover:underline sm:text-left"
            >
              Return to incident dashboard
            </Link>
            <Button
              type="submit"
              loading={flowStatus === "submitting"}
              loadingLabel="Creating incident"
              disabled={controlsDisabled}
              className="w-full sm:w-auto"
            >
              Create incident and investigate
            </Button>
          </div>
        </fieldset>
      </form>
    </main>
  );
}
