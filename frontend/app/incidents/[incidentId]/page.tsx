import { InvestigationWorkspace } from "./workspace";

export default function IncidentWorkspacePage({
  params,
}: {
  params: { incidentId: string };
}) {
  return <InvestigationWorkspace incidentId={params.incidentId} />;
}
