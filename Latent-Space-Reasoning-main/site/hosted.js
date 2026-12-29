// Browser port of ProjectDocsHost (experiments/latent_context_app.py) for the
// static site. Same spans, ids, ranking and pack shape; keep the two in step.
"use strict";
(() => {
  const encoder = new TextEncoder();
  const sha256 = async bytes => [...new Uint8Array(await crypto.subtle.digest(
    "SHA-256", typeof bytes === "string" ? encoder.encode(bytes) : bytes))]
    .map(b => b.toString(16).padStart(2, "0")).join("");
  const terms = value => value.toLowerCase().match(/[a-z0-9]{2,}/g) || [];

  async function loadDocument({ file, sha256: expected }) {
    const response = await fetch("/docs/" + file);
    if (!response.ok) throw Error(`Could not load ${file} (HTTP ${response.status})`);
    const raw = await response.arrayBuffer();
    const digest = await sha256(raw);
    if (digest !== expected) throw Error(`Source verification failed for ${file}; reload the page.`);
    const text = new TextDecoder("utf-8", { ignoreBOM: true }).decode(raw);
    const spans = [];
    for (const match of text.matchAll(/\S[\s\S]*?(?=\r?\n[ \t]*\r?\n|$(?![\s\S]))/g)) {
      let body = match[0].trim();
      const characters = Array.from(body);
      if (characters.length > 1800) {
        body = characters.slice(0, 1800).join("");
        const cut = body.lastIndexOf(" ");
        if (cut >= 0) body = body.slice(0, cut);
      }
      if (!body) continue;
      const start = encoder.encode(text.slice(0, match.index)).length;
      spans.push({ start, body });
    }
    return Promise.all(spans.map(async ({ start, body }) => ({
      id: (await sha256(`${file}:${start}:${digest}`)).slice(0, 20),
      file, page: null, start_byte: start, end_byte: start + encoder.encode(body).length,
      text: body, sha256: await sha256(body), source_sha256: digest, offsets: "UTF-8 byte offsets",
    })));
  }

  async function load() {
    const response = await fetch("/manifest.json");
    if (!response.ok) throw Error(`Could not load the document list (HTTP ${response.status})`);
    const manifest = await response.json();
    return { ...manifest, spans: (await Promise.all(manifest.documents.map(loadDocument))).flat() };
  }
  let loading;
  const index = () => loading ||= load().catch(error => { loading = undefined; throw error; });

  function find(spans, question, k) {
    const query = [...new Set(terms(question))];
    return spans.map(span => {
      const counts = new Map();
      for (const word of terms(span.text)) counts.set(word, (counts.get(word) || 0) + 1);
      const score = query.reduce((sum, word) => sum + (counts.has(word) ? 1 + Math.log(counts.get(word)) : 0), 0);
      return { score, span };
    }).filter(row => row.score > 0).sort((a, b) => b.score - a.score ||
      (a.span.file < b.span.file ? -1 : a.span.file > b.span.file ? 1 : a.span.start_byte - b.span.start_byte))
      .slice(0, Math.max(1, Math.min(16, Math.trunc(k)))).map(row => row.span);
  }

  function pack(data, question, k, started) {
    const spans = find(data.spans, question, k);
    const files = [...new Set(spans.map(span => span.file))];
    const query = new Set(terms(question));
    const seen = new Map();
    for (const span of spans) for (const term of terms(span.text)) seen.set(term, (seen.get(term) || 0) + 1);
    return {
      corpus: data.corpus, corpus_description: data.description,
      facets: files.map(file => ({ topic: file, spans: spans.filter(span => span.file === file) })),
      coverage: {
        returned_spans: spans.length, returned_files: files.length,
        indexed_files: data.documents.length, indexed_spans: data.spans.length,
        thin_or_unseen_query_terms: [...query].filter(term => !seen.has(term)).sort(),
      },
      ambiguity: { note: "Offline lexical matches only; relevance and completeness are not guaranteed." },
      related_topics: [...seen].filter(([term]) => !query.has(term) && term.length > 3)
        .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).slice(0, 8).map(([term]) => term),
      seconds: (performance.now() - started) / 1000, truncated: false,
    };
  }

  window.latentHosted = {
    user: { name: "Guest demo", demo: true },
    async invoke({ method, question = "", options = {}, arguments: args = {} }, progress) {
      const data = await index(), started = performance.now();
      if (method === "status") return { ready: true, corpora: { [data.corpus]: data.description } };
      if (method === "ask") {
        if (!question.trim() || question.length > 4096) throw Error("Provide a nonempty question up to 4096 characters.");
        progress?.({ step: 1, operation: "lexical_search", why: "Find matching approved project documentation.",
          regions: ["in your browser", "source-verified"] });
        return pack(data, question, options.k ?? 8, started);
      }
      if (["open_span", "follow_reference", "neighbors"].includes(method)) {
        const span = data.spans.find(item => item.id === (args.id || args.span_id));
        if (!span) throw Error("Unknown project document span.");
        let passages = [span];
        if (method === "neighbors") {
          const siblings = data.spans.filter(item => item.file === span.file), at = siblings.indexOf(span);
          passages = siblings.slice(Math.max(0, at - 2), at + 3);
        }
        return { passages, seconds: (performance.now() - started) / 1000 };
      }
      throw Error("Unsupported operation.");
    },
  };
})();
