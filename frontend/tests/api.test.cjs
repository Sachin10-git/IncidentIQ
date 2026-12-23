const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const ts = require("typescript");

function loadTypeScript(relativePath, dependencies = {}) {
  const filePath = path.resolve(__dirname, "..", relativePath);
  const source = fs.readFileSync(filePath, "utf8");
  const output = ts.transpile(source, {
    module: ts.ModuleKind.CommonJS,
    target: ts.ScriptTarget.ES2022,
  });
  const loaded = { exports: {} };
  const localRequire = (specifier) => dependencies[specifier] ?? require(specifier);
  new Function("require", "module", "exports", output)(localRequire, loaded, loaded.exports);
  return loaded.exports;
}

const sse = loadTypeScript("lib/api/sse.ts");
const incidents = loadTypeScript("lib/api/incidents.ts", { "./sse": sse });
const dashboard = loadTypeScript("lib/api/dashboard.ts");
const documents = loadTypeScript("lib/api/documents.ts");
const evaluations = loadTypeScript("lib/api/evaluations.ts");
const workspace = loadTypeScript("lib/api/workspace.ts");
const evaluationProxy = loadTypeScript("app/api/backend/[...path]/route.ts");
const { NextRequest } = require("next/server");

async function withMockFetch(implementation, run) {
  const original = global.fetch;
  global.fetch = implementation;
  try {
    await run();
  } finally {
    global.fetch = original;
  }
}

test("SSE parser handles split CRLF input, multiline data and comments", () => {
  const parser = new sse.SseParser();
  assert.deepEqual(parser.push(": heartbeat\r\nevent: investigation_started\r\ndata: {\"a\":\r"), []);
  assert.deepEqual(parser.push("\ndata: 1}\r\n\r\n"), [
    { event: "investigation_started", data: "{\"a\":\n1}" },
  ]);
});

test("SSE parser dispatches a final unterminated frame", () => {
  const parser = new sse.SseParser();
  assert.deepEqual(parser.push("event: complete\ndata: done", true), [
    { event: "complete", data: "done" },
  ]);
});

test("incident submission sends JSON and returns the created incident", async () => {
  const incident = {
    incident_id: "INC-TEST",
    title: "API errors",
    description: "Requests fail",
    severity: "high",
    created_at: "2026-12-21T10:00:00Z",
    status: "submitted",
  };
  await withMockFetch(async (url, options) => {
    assert.equal(url, "/api/backend/incidents");
    assert.equal(options.method, "POST");
    assert.equal(options.headers["Content-Type"], "application/json");
    assert.equal(JSON.parse(options.body).title, "API errors");
    return new Response(JSON.stringify(incident), { status: 201 });
  }, async () => {
    assert.deepEqual(await incidents.submitIncident({ title: "API errors" }), incident);
  });
});

test("incident submission maps validation errors without exposing raw payload", async () => {
  await withMockFetch(async () => new Response(JSON.stringify({ detail: [
    { loc: ["body", "title"], msg: "Field required", input: "sensitive value" },
  ] }), { status: 422 }), async () => {
    await assert.rejects(incidents.submitIncident({}), (error) => {
      assert.equal(error.status, 422);
      assert.equal(error.message, "Please correct the highlighted fields.");
      assert.deepEqual(error.fieldErrors, { title: "Field required" });
      assert.equal(error.message.includes("sensitive value"), false);
      return true;
    });
  });
});

test("incident submission treats an incomplete successful response as uncertain", async () => {
  await withMockFetch(async () => new Response(JSON.stringify({ title: "Created" }), { status: 201 }), async () => {
    await assert.rejects(incidents.submitIncident({}), (error) => {
      assert.equal(error.status, 201);
      assert.match(error.message, /may have been created/);
      assert.match(error.message, /Check the dashboard/);
      return true;
    });
  });
});

test("submission HTTP errors retain status and hide server exception details", async () => {
  for (const [status, detail] of [[400, "Invalid incident request."], [404, "Route not found."]]) {
    await withMockFetch(async () => new Response(JSON.stringify({ detail }), { status }), async () => {
      await assert.rejects(incidents.submitIncident({}), (error) => {
        assert.equal(error.status, status);
        assert.equal(error.message, detail);
        return true;
      });
    });
  }

  await withMockFetch(async () => new Response(JSON.stringify({ detail: "provider-secret and stack trace" }), { status: 500 }), async () => {
    await assert.rejects(incidents.submitIncident({}), (error) => {
      assert.equal(error.status, 500);
      assert.equal(error.message, "IncidentIQ could not complete the request. Try again later.");
      assert.equal(error.message.includes("provider-secret"), false);
      return true;
    });
  });
});

test("all read API clients use a safe message for server errors", async () => {
  const calls = [
    () => dashboard.fetchIncidentMetrics(),
    () => documents.fetchKnowledgeDocuments({ page: 1, pageSize: 20, sourceType: "", search: "" }),
    () => evaluations.fetchEvaluationRuns(),
    () => workspace.fetchIncidentWorkspace("INC-TEST"),
  ];
  for (const call of calls) {
    await withMockFetch(async () => new Response(JSON.stringify({ detail: "secret provider body" }), { status: 500 }), async () => {
      await assert.rejects(call(), (error) => {
        if ("status" in error) assert.equal(error.status, 500);
        assert.equal(error.message, "IncidentIQ could not complete the request. Try again later.");
        assert.equal(error.message.includes("secret provider body"), false);
        return true;
      });
    });
  }
});

test("evaluation detail proxy forwards Phase 2 and uppercase Phase 4 report IDs", async () => {
  const reportIds = [
    "naive_rag_baseline",
    "phase4_graph_evaluation_20261220T163553717292Z_621d9d53",
  ];
  for (const reportId of reportIds) {
    let clientUrl = "";
    await withMockFetch(async (url) => {
      clientUrl = String(url);
      return new Response(JSON.stringify({ run: { run_id: reportId } }), { status: 200 });
    }, async () => {
      const detail = await evaluations.fetchEvaluationReport(reportId);
      assert.equal(detail.run.run_id, reportId);
    });
    assert.equal(clientUrl, `/api/backend/evaluations/${reportId}`);

    let forwardedUrl = "";
    await withMockFetch(async (url, options) => {
      assert.equal(options.method, "GET");
      forwardedUrl = String(url);
      return new Response(JSON.stringify({ run_id: reportId }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }, async () => {
      const request = new NextRequest(`http://localhost/api/backend/evaluations/${reportId}`);
      const response = await evaluationProxy.GET(request, {
        params: { path: ["evaluations", reportId] },
      });
      assert.equal(response.status, 200);
      assert.equal((await response.json()).run_id, reportId);
      assert.equal(new URL(forwardedUrl).pathname, `/api/evaluations/${reportId}`);
    });
  }
});

test("unavailable submission API returns a safe retry message", async () => {
  await withMockFetch(async () => { throw new Error("internal detail"); }, async () => {
    await assert.rejects(incidents.submitIncident({}), (error) => {
      assert.equal(error.status, null);
      assert.match(error.message, /Check the incident dashboard/);
      assert.equal(error.message.includes("internal detail"), false);
      return true;
    });
  });
});

test("one-shot stream parses actual progress and makes exactly one request", async () => {
  const event = {
    incident_id: "INC-TEST",
    run_id: "run-1",
    event_type: "investigation_started",
    timestamp: "2026-12-21T10:00:00Z",
    progress: { status: "investigating", message: "Started" },
  };
  let requests = 0;
  await withMockFetch(async () => {
    requests += 1;
    return new Response(`event: investigation_started\ndata: ${JSON.stringify(event)}\n\n`, {
      headers: { "Content-Type": "text/event-stream" },
    });
  }, async () => {
    const received = [];
    await incidents.startInvestigationStream("INC-TEST", {
      signal: new AbortController().signal,
      onEvent: (value) => received.push(value),
    });
    assert.deepEqual(received, [event]);
    assert.equal(requests, 1);
  });
});

test("one-shot stream preserves conflict status and does not retry", async () => {
  let requests = 0;
  await withMockFetch(async () => {
    requests += 1;
    return new Response(JSON.stringify({ detail: "An investigation is already running." }), {
      status: 409,
      headers: { "Content-Type": "application/json" },
    });
  }, async () => {
    await assert.rejects(
      incidents.startInvestigationStream("INC-TEST", {
        signal: new AbortController().signal,
        onEvent: () => assert.fail("No event should be emitted on conflict"),
      }),
      (error) => error.status === 409,
    );
    assert.equal(requests, 1);
  });
});

test("interrupted one-shot stream reports uncertainty without reconnecting", async () => {
  let requests = 0;
  await withMockFetch(async () => {
    requests += 1;
    throw new Error("network failure");
  }, async () => {
    await assert.rejects(
      incidents.startInvestigationStream("INC-TEST", {
        signal: new AbortController().signal,
        onEvent: () => {},
      }),
      (error) => {
        assert.equal(error.status, null);
        assert.match(error.message, /may still be running/);
        return true;
      },
    );
    assert.equal(requests, 1);
  });
});

test("stream rejects malformed content type and invalid event data", async (t) => {
  await t.test("content type", async () => {
    await withMockFetch(async () => new Response("not SSE", { status: 200 }), async () => {
      await assert.rejects(
        incidents.startInvestigationStream("INC-TEST", {
          signal: new AbortController().signal,
          onEvent: () => {},
        }),
        /invalid progress response/,
      );
    });
  });
  await t.test("event data", async () => {
    await withMockFetch(async () => new Response("event: bad\ndata: nope\n\n", {
      headers: { "Content-Type": "text/event-stream" },
    }), async () => {
      await assert.rejects(
        incidents.startInvestigationStream("INC-TEST", {
          signal: new AbortController().signal,
          onEvent: () => {},
        }),
        /invalid data/,
      );
    });
  });
});
