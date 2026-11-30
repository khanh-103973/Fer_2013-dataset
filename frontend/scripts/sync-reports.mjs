import { copyFileSync, existsSync, mkdirSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, "..");
const repoRoot = path.resolve(frontendRoot, "..");
const sourceReportsDir = path.join(repoRoot, "reports");
const targetReportsDir = path.join(frontendRoot, "public", "reports");

mkdirSync(targetReportsDir, { recursive: true });

// Clear old synced subdirectories cleanly while keeping manifest.json
for (const item of readdirSync(targetReportsDir, { withFileTypes: true })) {
  if (item.isDirectory()) {
    rmSync(path.join(targetReportsDir, item.name), { recursive: true, force: true });
  }
}

const manifest = {
  generatedAt: new Date().toISOString(),
  reports: [],
};

if (existsSync(sourceReportsDir)) {
  const rawDirs = readdirSync(sourceReportsDir, { withFileTypes: true })
    .filter((entry) => entry.isDirectory() && !entry.name.startsWith("_"))
    .sort((a, b) => a.name.localeCompare(b.name));
  const dirNames = new Set(rawDirs.map((d) => d.name));
  // Exclude obsolete 10-epoch baseline when the full 30-epoch report exists
  const dirs = rawDirs.filter(
    (entry) => !(entry.name === "test_cnn_baseline" && dirNames.has("test_cnn_baseline_30ep"))
  );

  for (const dir of dirs) {
    const srcFolder = path.join(sourceReportsDir, dir.name);
    const metricsSrc = path.join(srcFolder, "metrics.json");
    if (!existsSync(metricsSrc)) continue;

    const destFolder = path.join(targetReportsDir, dir.name);
    mkdirSync(destFolder, { recursive: true });
    copyFileSync(metricsSrc, path.join(destFolder, "metrics.json"));

    const entry = {
      id: dir.name,
      title: dir.name,
      metricsPath: `/reports/${dir.name}/metrics.json`,
    };

    const optionalFiles = [
      ["per_class.csv", "perClassCsvPath"],
      ["history_snapshot.json", "historySnapshotPath"],
      ["learning_curves.png", "learningCurvesPath"],
    ];

    for (const [filename, key] of optionalFiles) {
      const candidate = path.join(srcFolder, filename);
      if (existsSync(candidate)) {
        copyFileSync(candidate, path.join(destFolder, filename));
        entry[key] = `/reports/${dir.name}/${filename}`;
      }
    }

    manifest.reports.push(entry);
  }
}

const sourceFiguresDir = path.join(sourceReportsDir, "figures");
const targetFiguresDir = path.join(targetReportsDir, "figures");
let syncedFiguresCount = 0;
if (existsSync(sourceFiguresDir)) {
  mkdirSync(targetFiguresDir, { recursive: true });
  for (const item of readdirSync(sourceFiguresDir, { withFileTypes: true })) {
    if (item.isFile() && /\.(png|jpg|jpeg|webp)$/i.test(item.name)) {
      copyFileSync(
        path.join(sourceFiguresDir, item.name),
        path.join(targetFiguresDir, item.name)
      );
      syncedFiguresCount += 1;
    }
  }
}

writeFileSync(
  path.join(targetReportsDir, "manifest.json"),
  JSON.stringify(manifest, null, 2) + "\n",
  "utf-8"
);

console.log(
  `[sync-reports] Synced ${manifest.reports.length} report(s) and ${syncedFiguresCount} figure(s) from ${sourceReportsDir} -> ${targetReportsDir}`
);
