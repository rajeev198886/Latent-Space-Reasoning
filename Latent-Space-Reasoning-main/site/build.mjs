// Assembles the static site: the shared dashboard, its browser backend, and only
// the documents on the project_docs allow-list. Usage: node site/build.mjs [outdir]
import { createHash } from "node:crypto";
import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const out = resolve(process.argv[2] || join(root, "dist"));
const json = file => JSON.parse(readFileSync(join(root, file), "utf8"));
const corpus = "project_docs";
const entry = json("corpora.json")[corpus];

rmSync(out, { recursive: true, force: true });
mkdirSync(join(out, "docs"), { recursive: true });
const documents = json(entry.config).allowed_paths.map(file => {
  const raw = readFileSync(join(root, entry.source_root, file));
  mkdirSync(dirname(join(out, "docs", file)), { recursive: true });
  writeFileSync(join(out, "docs", file), raw);
  return { file, sha256: createHash("sha256").update(raw).digest("hex") };
});
writeFileSync(join(out, "manifest.json"), JSON.stringify({ corpus, description: entry.description, documents }));
cpSync(join(root, "site/hosted.js"), join(out, "hosted.js"));

const page = readFileSync(join(root, "experiments/latent_context_ui.html"), "utf8");
if (page.split("<script>").length !== 2) throw Error("Expected exactly one inline script in the dashboard");
writeFileSync(join(out, "index.html"), page.replace("<script>", '<script src="/hosted.js"></script>\n<script>'));
console.log(`Built ${documents.length} documents into ${out}`);
