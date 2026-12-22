"use client";

import { useEffect, useState, type FormEvent } from "react";
import {
  Button,
  EmptyState,
  ErrorState,
  LoadingIndicator,
  SelectInput,
  Skeleton,
  StatusBadge,
} from "@/components/ui";
import {
  DocumentApiError,
  fetchKnowledgeDocumentDetails,
  fetchKnowledgeDocuments,
  safeSourceHref,
  type DocumentSourceType,
  type KnowledgeDocument,
  type KnowledgeDocumentDetails,
} from "@/lib/api/documents";

const PAGE_SIZE = 20;
const CHUNK_PAGE_SIZE = 10;
const sourceLabels: Record<DocumentSourceType, string> = {
  postmortem: "Postmortem",
  github_issue: "GitHub issue",
  synthetic: "Synthetic scenario",
};

function formatDate(value: string | null) {
  if (!value) return "Unavailable";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? "Unavailable"
    : new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

function SourceLink({ url }: { url: string | null }) {
  const safeUrl = safeSourceHref(url);
  return safeUrl ? (
    <a
      href={safeUrl}
      target="_blank"
      rel="noreferrer"
      className="text-signal-hover underline underline-offset-2 focus-visible:rounded-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal"
    >
      Open original source
    </a>
  ) : <span className="text-muted">Original source URL unavailable</span>;
}

function DocumentRow({
  document,
  selected,
  onSelect,
}: {
  document: KnowledgeDocument;
  selected: boolean;
  onSelect: (id: string) => void;
}) {
  return (
    <li className={`border-b border-border last:border-b-0 ${selected ? "bg-signal-subtle" : ""}`}>
      <button
        type="button"
        aria-pressed={selected}
        onClick={() => onSelect(document.document_id)}
        className="iiq-interactive w-full min-w-0 px-3 py-3 text-left hover:bg-canvas focus-visible:relative focus-visible:z-10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-signal sm:px-4"
      >
        <span className="flex min-w-0 items-start justify-between gap-3">
          <span className="min-w-0">
            <span className="block truncate text-body font-semibold text-ink">
              {document.title || document.source_name || document.document_id}
            </span>
            <span className="mt-1 block break-all font-mono text-label text-muted">{document.document_id}</span>
          </span>
          <StatusBadge tone={selected ? "active" : "neutral"}>
            {sourceLabels[document.source_type]}
          </StatusBadge>
        </span>
        <span className="mt-2 block truncate text-label text-muted">
          {[document.service, document.component].filter(Boolean).join(" · ") || "Service metadata unavailable"}
        </span>
        <span className="mt-1 block truncate text-label text-muted">
          {[document.environment, document.version && `v${document.version}`, formatDate(document.created_at ?? document.collected_at)].filter(Boolean).join(" · ")}
        </span>
        {document.source_url ? <span className="mt-1 block truncate font-mono text-label text-signal-hover">{safeSourceHref(document.source_url) ?? "Source URL unavailable"}</span> : null}
      </button>
    </li>
  );
}

function MetadataRow({ label, value }: { label: string; value: string | null }) {
  return (
    <div className="min-w-0 border-b border-border py-2 last:border-b-0 sm:grid sm:grid-cols-[9rem_1fr] sm:gap-3">
      <dt className="text-label font-semibold text-muted">{label}</dt>
      <dd className="mt-0.5 break-words text-label text-ink sm:mt-0">{value || "Unavailable"}</dd>
    </div>
  );
}

function DocumentDetail({
  data,
  page,
  loading,
  error,
  notFound,
  onPageChange,
  onRetry,
}: {
  data: KnowledgeDocumentDetails | null;
  page: number;
  loading: boolean;
  error: string | null;
  notFound: boolean;
  onPageChange: (page: number) => void;
  onRetry: () => void;
}) {
  if (loading && !data) {
    return <section aria-label="Loading selected document" aria-busy="true" className="space-y-4"><LoadingIndicator label="Loading document chunks" /><Skeleton shape="block" /><Skeleton shape="block" /></section>;
  }
  if (error && !data) {
    if (notFound) {
      return <EmptyState title="Document not found" description="No indexed chunks match this document ID. Refresh the document list to check whether the index changed." action={<Button onClick={onRetry}>Check again</Button>} />;
    }
    return <ErrorState title="Document details unavailable" description={error} action={<Button onClick={onRetry}>Retry document details</Button>} />;
  }
  if (!data) {
    return <EmptyState title="Select a document" description="Choose a knowledge-base document to inspect its indexed chunks and provenance." />;
  }

  const document = data.document;
  return (
    <section aria-labelledby="selected-document-title" aria-busy={loading} className="min-w-0">
      {error ? <div className="mb-4"><ErrorState title="Chunk refresh failed" description={`${error} Showing the last successfully loaded document data.`} /></div> : null}
      <header className="border-b border-border pb-4">
        <p className="text-label font-semibold uppercase tracking-[0.08em] text-signal-hover">Selected document</p>
        <h2 id="selected-document-title" className="mt-1 break-words text-section font-semibold text-ink">
          {document.title || document.source_name || document.document_id}
        </h2>
        <p className="mt-1 break-all font-mono text-label text-muted">{document.document_id}</p>
        <p className="mt-3"><SourceLink url={document.source_url} /></p>
      </header>

      <section aria-labelledby="document-metadata-heading" className="mt-4">
        <h3 id="document-metadata-heading" className="text-body font-semibold text-ink">Document metadata</h3>
        <dl className="mt-2">
          <MetadataRow label="Source type" value={sourceLabels[document.source_type]} />
          <MetadataRow label="Source name" value={document.source_name} />
          <MetadataRow label="Service" value={document.service} />
          <MetadataRow label="Component" value={document.component} />
          <MetadataRow label="Environment" value={document.environment} />
          <MetadataRow label="Version" value={document.version} />
          <MetadataRow label="Document type" value={document.document_type} />
          <MetadataRow label="Scenario" value={document.scenario_id} />
          <MetadataRow label="Created" value={formatDate(document.created_at)} />
          <MetadataRow label="Collected" value={formatDate(document.collected_at)} />
        </dl>
      </section>

      <section aria-labelledby="chunks-heading" className="mt-6 border-t border-border pt-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div><h3 id="chunks-heading" className="text-body font-semibold text-ink">Extracted chunks</h3><p className="mt-1 text-label text-muted">{data.total_chunks} indexed chunk(s) · ordered by chunk index</p></div>
          {loading ? <LoadingIndicator label="Refreshing chunks" /> : null}
        </div>
        {data.chunks.length ? (
          <ol className="mt-3 divide-y divide-border border-y border-border">
            {data.chunks.map((chunk) => (
              <li key={chunk.chunk_id} className="py-4">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div><h4 className="text-label font-semibold text-ink">Chunk {chunk.chunk_index + 1} of {chunk.chunk_count}{chunk.section_title ? ` · ${chunk.section_title}` : ""}</h4><p className="mt-1 break-all font-mono text-label text-muted">{chunk.chunk_id}</p></div>
                  <SourceLink url={chunk.source_url} />
                </div>
                <dl className="mt-3 grid gap-x-4 gap-y-2 text-label sm:grid-cols-2">
                  <MetadataRow label="Service / component" value={[chunk.service, chunk.component].filter(Boolean).join(" / ") || null} />
                  <MetadataRow label="Environment / version" value={[chunk.environment, chunk.version].filter(Boolean).join(" / ") || null} />
                  <MetadataRow label="Created / updated" value={[chunk.created_at && formatDate(chunk.created_at), chunk.updated_at && formatDate(chunk.updated_at)].filter(Boolean).join(" · ") || null} />
                  <MetadataRow label="Incident period" value={[chunk.incident_start && formatDate(chunk.incident_start), chunk.incident_end && formatDate(chunk.incident_end)].filter(Boolean).join(" – ") || null} />
                </dl>
                <details className="mt-3 rounded-sm border border-border bg-canvas px-3 py-2">
                  <summary className="cursor-pointer text-label font-semibold text-ink focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-signal">Show extracted chunk text</summary>
                  <p className="mt-2 whitespace-pre-wrap break-words font-mono text-label leading-relaxed text-ink">{chunk.text}</p>
                </details>
              </li>
            ))}
          </ol>
        ) : <EmptyState title="No chunks on this page" description="This document has no chunk content available for the selected page." />}
        {data.total_pages > 1 ? (
          <nav aria-label="Document chunk pages" className="mt-4 flex items-center justify-between gap-3">
            <Button variant="secondary" disabled={page <= 1 || loading} onClick={() => onPageChange(page - 1)}>Previous chunks</Button>
            <span aria-live="polite" className="font-mono text-label text-muted">Page {data.page} of {data.total_pages}</span>
            <Button variant="secondary" disabled={page >= data.total_pages || loading} onClick={() => onPageChange(page + 1)}>Next chunks</Button>
          </nav>
        ) : null}
      </section>
    </section>
  );
}

export function EvidenceExplorer() {
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]);
  const [documentPage, setDocumentPage] = useState(1);
  const [totalDocuments, setTotalDocuments] = useState(0);
  const [totalDocumentPages, setTotalDocumentPages] = useState(0);
  const [sourceType, setSourceType] = useState<DocumentSourceType | "">("");
  const [searchText, setSearchText] = useState("");
  const [appliedSearch, setAppliedSearch] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detailPage, setDetailPage] = useState(1);
  const [detail, setDetail] = useState<KnowledgeDocumentDetails | null>(null);
  const [listLoading, setListLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [listError, setListError] = useState<string | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [detailNotFound, setDetailNotFound] = useState(false);
  const [listRetry, setListRetry] = useState(0);
  const [detailRetry, setDetailRetry] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setListLoading(true);
    setListError(null);
    fetchKnowledgeDocuments(
      { page: documentPage, pageSize: PAGE_SIZE, sourceType, search: appliedSearch },
      controller.signal,
    )
      .then((result) => {
        if (controller.signal.aborted) return;
        setDocuments(result.documents);
        setTotalDocuments(result.total_count);
        setTotalDocumentPages(result.total_pages);
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setListError(error instanceof Error ? error.message : "The document catalog is unavailable.");
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setListLoading(false);
      });
    return () => controller.abort();
  }, [documentPage, sourceType, appliedSearch, listRetry]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      setDetailError(null);
      setDetailNotFound(false);
      return;
    }
    const controller = new AbortController();
    setDetailLoading(true);
    setDetailError(null);
    setDetailNotFound(false);
    fetchKnowledgeDocumentDetails(selectedId, { page: detailPage, pageSize: CHUNK_PAGE_SIZE }, controller.signal)
      .then((result) => {
        if (!controller.signal.aborted) setDetail(result);
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setDetailError(error instanceof Error ? error.message : "Document details are unavailable.");
          setDetailNotFound(error instanceof DocumentApiError && error.status === 404);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setDetailLoading(false);
      });
    return () => controller.abort();
  }, [selectedId, detailPage, detailRetry]);

  function applySearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setDocumentPage(1);
    setAppliedSearch(searchText.trim());
  }

  function selectDocument(documentId: string) {
    if (documentId === selectedId) return;
    setSelectedId(documentId);
    setDetailPage(1);
    setDetail(null);
  }

  const selectedOnPage = documents.some((document) => document.document_id === selectedId);

  return (
    <main className="mx-auto w-full max-w-content min-w-0 pb-12">
      <header className="border-b border-border pb-5">
        <p className="text-label font-semibold uppercase tracking-[0.1em] text-signal-hover">Knowledge base</p>
        <h1 className="mt-1 text-page font-semibold tracking-tight text-ink">Evidence Explorer</h1>
        <p className="mt-2 max-w-reading text-body text-muted">Browse indexed source records and inspect the extracted chunks used as investigation evidence.</p>
      </header>

      <div className="mt-5 grid min-w-0 gap-7 lg:grid-cols-[minmax(18rem,0.8fr)_minmax(0,1.4fr)] lg:gap-9">
        <section aria-labelledby="document-list-heading" aria-busy={listLoading} className="min-w-0">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 id="document-list-heading" className="text-section font-semibold text-ink">Documents</h2>
            <span className="font-mono text-label text-muted">{listLoading ? "Loading…" : `${totalDocuments} total`}</span>
          </div>
          <form onSubmit={applySearch} className="mt-4 grid gap-3 sm:grid-cols-[minmax(0,1fr)_auto]">
            <label htmlFor="document-search" className="grid gap-1.5 text-label font-semibold text-ink">
              Search title or document ID
              <input id="document-search" value={searchText} maxLength={200} onChange={(event) => setSearchText(event.target.value)} placeholder="Title or exact ID terms" className="iiq-control min-h-control w-full px-3 text-body placeholder:text-muted-subtle" />
            </label>
            <Button type="submit" variant="secondary" className="self-end">Search</Button>
          </form>
          <div className="mt-3">
            <SelectInput id="document-source-filter" label="Source type" value={sourceType} onChange={(event) => { setSourceType(event.target.value as DocumentSourceType | ""); setDocumentPage(1); }}>
              <option value="">All source types</option>
              <option value="postmortem">Postmortems</option>
              <option value="github_issue">GitHub issues</option>
              <option value="synthetic">Synthetic scenarios</option>
            </SelectInput>
          </div>

          {listError ? <div className="mt-4"><ErrorState title="Document catalog unavailable" description={listError} action={<Button onClick={() => setListRetry((value) => value + 1)}>Retry listing</Button>} /></div> : null}
          {listLoading && !documents.length ? <div aria-label="Loading documents" className="mt-4 space-y-3" aria-busy="true"><Skeleton /><Skeleton /><Skeleton /><Skeleton /></div> : null}
          {!listLoading && !listError && documents.length === 0 ? (
            <div className="mt-5"><EmptyState title={totalDocuments === 0 ? "Knowledge base is empty" : "No documents match"} description={totalDocuments === 0 ? "No indexed documents are available." : "Try another search term or source type."} /></div>
          ) : null}
          {documents.length ? (
            <>
              <ul aria-label="Knowledge base documents" className="mt-4 max-h-[42rem] overflow-y-auto border-y border-border">
                {documents.map((document) => <DocumentRow key={document.document_id} document={document} selected={selectedOnPage && selectedId === document.document_id} onSelect={selectDocument} />)}
              </ul>
              {totalDocumentPages > 1 ? <nav aria-label="Document pages" className="mt-3 flex items-center justify-between gap-2"><Button variant="secondary" disabled={documentPage <= 1 || listLoading} onClick={() => setDocumentPage((page) => page - 1)}>Previous</Button><span aria-live="polite" className="font-mono text-label text-muted">Page {documentPage} of {totalDocumentPages}</span><Button variant="secondary" disabled={documentPage >= totalDocumentPages || listLoading} onClick={() => setDocumentPage((page) => page + 1)}>Next</Button></nav> : null}
            </>
          ) : null}
        </section>

        <div className="min-w-0 border-t border-border pt-5 lg:border-l lg:border-t-0 lg:pl-7 lg:pt-0">
          <DocumentDetail
            data={detail}
            page={detailPage}
            loading={detailLoading}
            error={detailError}
            notFound={detailNotFound}
            onPageChange={setDetailPage}
            onRetry={() => setDetailRetry((value) => value + 1)}
          />
        </div>
      </div>
    </main>
  );
}
