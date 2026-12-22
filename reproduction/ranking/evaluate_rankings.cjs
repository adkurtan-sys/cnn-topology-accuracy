const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');

const folder = path.join(__dirname, 'generated');
const datasets = ['cifar10', 'cifar100', 'svhn'];
const proxies = ['NASWOT', 'SNIP', 'GraSP', 'SynFlow'];
const learners = ['topology_three', 'kernels_groups', 'kernels_groups_topology', 'GRAF'];
const methods = [...learners, ...proxies, 'NASGraph'];
const n = 54;
const fits = 500;
const trials = 100_000;
const family = datasets.length * proxies.length;

// Inputs are sorted by numeric architecture ID. Stable sorting breaks score ties by ID.
function scoreOrder(scores) {
  const order = Uint8Array.from(scores.map((_, i) => i).sort((a, b) => scores[a] - scores[b]));
  const tied = [];
  for (let start = 0; start < n;) {
    let end = start + 1;
    while (end < n && scores[order[start]] === scores[order[end]]) end++;
    if (end > start + 1) tied.push(start, end);
    start = end;
  }
  return { scores, order, tied };
}

function weightedRanks(sorted, weights, ranks) {
  const { order, scores } = sorted;
  let cumulative = 0;
  let variance = 0;
  for (let start = 0; start < n;) {
    let end = start + 1;
    let count = weights[order[start]];
    while (end < n && scores[order[start]] === scores[order[end]]) count += weights[order[end++]];
    // Twice the centered average rank, including repeats in a bootstrap sample.
    const rank = 2 * cumulative + count - n;
    for (let j = start; j < end; j++) ranks[order[j]] = rank;
    variance += count * rank * rank;
    cumulative += count;
    start = end;
  }
  return variance;
}

function spearman(sorted, weights, weightedReference, varianceReference, varianceWithoutAdditionalTies) {
  const { order, tied } = sorted;
  let last = 0;
  let cumulative = 0;
  let product = 0;
  let variance = varianceWithoutAdditionalTies;
  for (let group = 0; group < tied.length; group += 2) {
    const start = tied[group];
    const end = tied[group + 1];
    for (; last < start; last++) {
      const i = order[last];
      product += (2 * cumulative + weights[i] - n) * weightedReference[i];
      cumulative += weights[i];
    }
    let groupCount = 0;
    let groupReference = 0;
    let cubeSum = 0;
    for (; last < end; last++) {
      const i = order[last];
      groupCount += weights[i];
      groupReference += weightedReference[i];
      cubeSum += weights[i] ** 3;
    }
    // Merging ranks with tied scores removes the within-group rank variance.
    variance -= (groupCount ** 3 - cubeSum) / 3;
    product += (2 * cumulative + groupCount - n) * groupReference;
    cumulative += groupCount;
  }
  for (; last < n; last++) {
    const i = order[last];
    product += (2 * cumulative + weights[i] - n) * weightedReference[i];
    cumulative += weights[i];
  }
  return product / Math.sqrt(variance * varianceReference);
}

function kendallTauB(scores, measured) {
  let product = 0;
  let untiedScores = 0;
  let untiedMeasured = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const a = Math.sign(scores[i] - scores[j]);
      const b = Math.sign(measured[i] - measured[j]);
      if (a) untiedScores++;
      if (b) untiedMeasured++;
      product += a * b;
    }
  }
  return product / Math.sqrt(untiedScores * untiedMeasured);
}

function quantile(sorted, probability) {
  const index = (sorted.length - 1) * probability;
  const lower = Math.floor(index);
  return sorted[lower] + (index - lower) * (sorted[lower + 1] - sorted[lower]);
}

function readPredictions(dataset) {
  const [header, ...lines] = fs.readFileSync(path.join(folder, `${dataset}.csv`), 'utf8').trim().split(/\r?\n/);
  const labels = header.split(',');
  const rows = lines.map(line => line.split(','));
  assert.equal(labels[0], 'architecture_id');
  assert.equal(rows.length, n);
  assert.deepEqual(labels.slice(1, 3), ['observed', 'observed_hits']);
  assert.equal(labels.length, 3 + proxies.length + 1 + learners.length * fits);
  assert.equal(new Set(labels).size, labels.length);
  const identifiers = rows.map(row => row[0]);
  assert.deepEqual(identifiers, [...new Set(identifiers)].sort());
  assert(rows.every(row => row.length === labels.length));
  return Object.fromEntries(labels.slice(1).map((name, i) => {
    const scores = rows.map(row => Number(row[i + 1]));
    assert(scores.every(Number.isFinite));
    return [name, scoreOrder(scores)];
  }));
}

function selectTopFive(scores) {
  return scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b).slice(0, 5);
}

function evaluate(dataset) {
  const columns = readPredictions(dataset);
  // All means share a denominator of 5 x 10,000. Rank their integer numerators
  // and use the recorded percentages only for the magnitude of regret.
  const measured = columns.observed_hits;
  const percentages = columns.observed.scores;
  assert(measured.scores.every(hits => Number.isInteger(hits) && hits >= 0 && hits <= 50_000));
  const referenceTopFive = new Set(selectTopFive(measured.scores));
  const bestMeasured = Math.max(...percentages);
  const bootstrap = fs.readFileSync(path.join(folder, 'bootstrap_counts.bin'));
  assert.equal(bootstrap.length, n * trials);

  const weights = new Uint8Array(n);
  const ranks = new Int16Array(n);
  const weightedReference = new Int16Array(n);
  function useWeights(counts) {
    weights.set(counts);
    const varianceReference = weightedRanks(measured, weights, ranks);
    let cubes = 0;
    let total = 0;
    for (let i = 0; i < n; i++) {
      weightedReference[i] = ranks[i] * weights[i];
      total += weights[i];
      cubes += weights[i] ** 3;
    }
    assert.equal(total, n);
    return [varianceReference, (n ** 3 - cubes) / 3];
  }

  const fitted = Object.fromEntries(methods.map(method => [method, learners.includes(method)
    ? Array.from({ length: fits }, (_, i) => columns[`${method}_${i + 1}`])
    : [columns[method]]]));
  const [referenceVariance, noTiesVariance] = useWeights(new Uint8Array(n).fill(1));
  const results = {};
  for (const method of methods) {
    const values = { spearman: 0, tau: 0, overlap_count: 0, regret_pp: 0 };
    const methodFits = fitted[method];
    for (const prediction of methodFits) {
      const chosen = selectTopFive(prediction.scores);
      values.spearman += spearman(prediction, weights, weightedReference, referenceVariance, noTiesVariance);
      values.tau += kendallTauB(prediction.scores, measured.scores);
      values.overlap_count += chosen.filter(i => referenceTopFive.has(i)).length;
      values.regret_pp += bestMeasured - Math.max(...chosen.map(i => percentages[i]));
    }
    results[method] = Object.fromEntries(Object.entries(values).map(([key, value]) => [key, value / methodFits.length]));
    results[method].fits = methodFits.length;
  }

  const differences = proxies.map(() => new Float64Array(trials));
  for (let trial = 0; trial < trials; trial++) {
    const [refVariance, noTies] = useWeights(bootstrap.subarray(trial * n, (trial + 1) * n));
    let summed = 0;
    for (const fit of fitted.topology_three) summed += spearman(fit, weights, weightedReference, refVariance, noTies);
    for (let i = 0; i < proxies.length; i++) {
      differences[i][trial] = summed / fits - spearman(columns[proxies[i]], weights, weightedReference, refVariance, noTies);
    }
  }

  const p = 0.05 / (2 * family);
  for (let i = 0; i < proxies.length; i++) {
    const values = differences[i];
    assert(values.every(Number.isFinite));
    values.sort();
    const method = proxies[i];
    results[method].delta = results.topology_three.spearman - results[method].spearman;
    results[method].intervals = [0.025, 0.975, p, 1 - p].map(probability => quantile(values, probability));
  }
  return results;
}

function checkReference(results) {
  const expected = JSON.parse(fs.readFileSync(path.join(__dirname, 'reference', 'published_metrics.json'), 'utf8'));
  let largestError = 0;
  for (const dataset of datasets) {
    for (const method of methods) {
      const metrics = expected[dataset][method];
      const actual = results[dataset][method];
      for (const [metric, target] of Object.entries(metrics)) {
        const a = Array.isArray(target) ? actual[metric] : [actual[metric]];
        const b = Array.isArray(target) ? target : [target];
        for (let i = 0; i < b.length; i++) {
          const error = Math.abs(a[i] - b[i]);
          assert(error < 1e-10, `${dataset} ${method} ${metric}: ${a[i]} versus ${b[i]}`);
          largestError = Math.max(largestError, error);
        }
      }
    }
  }
  return largestError;
}

function writeResults(results) {
  const ranking = [];
  const shortlist = [];
  const intervals = [];
  for (const dataset of datasets) {
    for (const method of methods) {
      const value = results[dataset][method];
      ranking.push([dataset, method, value.fits, value.spearman, value.tau]);
      shortlist.push([dataset, method, value.fits, value.overlap_count, value.regret_pp]);
      if (proxies.includes(method)) intervals.push([dataset, method, value.delta, ...value.intervals]);
    }
  }
  const tables = [
    ['table5_s11_rank_metrics.csv', 'dataset,method,fits,spearman_rho,kendall_tau_b', ranking],
    ['s12_spearman_intervals.csv', 'dataset,proxy,delta_rho,percentile_lower,percentile_upper,bonferroni_lower,bonferroni_upper', intervals],
    ['s16_top_five.csv', 'dataset,method,fits,top_five_overlap,regret_pp', shortlist],
  ];
  for (const [name, header, rows] of tables) {
    fs.writeFileSync(path.join(folder, name), [header, ...rows.map(row => row.join(',')), ''].join('\n'));
  }
}

function startWorker(dataset) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(__filename, { workerData: dataset });
    worker.once('message', result => resolve([dataset, result]));
    worker.once('error', reject);
    worker.once('exit', code => {
      if (code !== 0) reject(new Error(`${dataset} worker exited with code ${code}`));
    });
  });
}

async function main() {
  const results = Object.fromEntries(await Promise.all(datasets.map(startWorker)));
  const maxError = checkReference(results);
  writeResults(results);
  console.log(`Verified ranking metrics against the archived estimates (largest discrepancy: ${maxError}).`);
}

if (isMainThread) {
  main().catch(error => { console.error(error); process.exitCode = 1; });
} else {
  parentPort.postMessage(evaluate(workerData));
}
