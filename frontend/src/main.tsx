import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

type Brier = Record<string, number>;
type Endpoint = {
  training: number;
  classes_seen: number;
  worst_balanced_accuracy: number;
  worst_brier: number;
};
type Research = {
  dataset: {
    scope: string;
    held_out: string;
    domains: Record<string, { pool: number; outcome: number }>;
    classes: string[];
    model: string;
    base_units: number;
    source_sha256: string;
    maximum_additional_units: number;
  } | null;
  model_domain_brier: Brier;
  reports: {
    officehome?: { cohorts: { fold_seed_count: number; mean_endpoints: Record<string, Endpoint>;
      runs: { budget: number }[] }[] };
    camelyon17?: { means: Record<string, number>; seeds: number[]; budget: number };
    newton?: { dimension: number; dense_seconds: number; matrix_free_seconds: number;
      dense_rss_kib: number; matrix_free_rss_kib: number }[];
    nucls?: { anchors: number; patients: number; sites: number; rater_columns: number; raw_class_votes: number };
    complementarity?: { controlled_variance: Record<string, string>;
      two_action_budget: { exact: string[]; greedy: string[]; greedy_regret: string } };
    cps?: { method: string; median_query_ms: number; exact_scores_fraction: number;
      optimum_recall: number }[];
  };
};
type Replay = {
  id: number;
  policy: string;
  base_units: number;
  additional_units: number;
  spent_additional_units: number;
  initial_domain_brier: Brier;
  rounds: { sample_id: string; class_name: string; unit_cost: number; domain_brier: Brier }[];
};
type Partner = { index: number; risk: number; evaluated: number };
type PartnerResult = {
  training_cost: number; training_risk: number; budget: number; costs: number[];
  dense: Partner | null; screened: Partner | null;
};

const names: Record<string, string> = {
  random: "Random", entropy: "Entropy", entropy_full: "Full-pool entropy",
  eer: "EER", robust_eer: "Robust EER", crossfit_robust_eer: "Cross-fitted robust EER",
  dense: "Dense", chunked: "Chunked", screened: "Streaming bound", screened_batch: "Batched bound",
};

async function request<T>(path: string, payload?: object): Promise<T> {
  const response = await fetch(path, payload === undefined ? undefined : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "Request failed. Check the replay budget and state.");
  }
  return response.json();
}

function ScoreBars({ scores }: { scores: Brier }) {
  return <div className="scores">
    {Object.entries(scores).map(([domain, score]) =>
      <div className="score" key={domain}>
        <span>{domain}</span>
        <div role="meter" aria-label={`${domain} Brier loss`} aria-valuemin={0} aria-valuemax={1}
          aria-valuenow={score} className="meter"><i style={{ width: `${score * 100}%` }} /></div>
        <strong>{score.toFixed(4)}</strong>
      </div>)}
  </div>;
}

function Reports({ reports }: { reports: Research["reports"] }) {
  return <div className="report-grid">
    {reports.officehome?.cohorts.map(cohort => <section className="paper" key={cohort.runs[0].budget}>
      <h2>OfficeHome policy comparison</h2>
      <p>{cohort.runs[0].budget} simulated units · {cohort.fold_seed_count} fold–seed pairs · development</p>
      <table><thead><tr><th>Policy</th><th>Training units</th><th>Worst balanced accuracy</th></tr></thead>
        <tbody>{Object.entries(cohort.mean_endpoints).map(([policy, row]) =>
          <tr key={policy}><th>{names[policy]}</th><td>{row.training}</td>
            <td>{(100 * row.worst_balanced_accuracy).toFixed(2)}%</td></tr>)}</tbody></table>
    </section>)}
    {reports.camelyon17 && <section className="paper">
      <h2>CAMELYON17-WILDS</h2>
      <p>{reports.camelyon17.budget} simulated units · {reports.camelyon17.seeds.length} paired seeds</p>
      <ScoreBars scores={Object.fromEntries(Object.entries(reports.camelyon17.means)
        .map(([policy, score]) => [names[policy], score]))} />
      <p>Worst-hospital patient-macro Brier on development patients.</p>
    </section>}
    {reports.newton && <section className="paper">
      <h2>Newton refit benchmark</h2>
      <p>Four candidates at each projected feature width. Time in seconds.</p>
      <table><thead><tr><th>Features</th><th>Dense</th><th>Matrix-free</th><th>Peak RSS dense / matrix-free</th></tr></thead>
        <tbody>{reports.newton.map(row => <tr key={row.dimension}><th>{row.dimension}</th>
          <td>{row.dense_seconds.toFixed(2)}</td><td>{row.matrix_free_seconds.toFixed(2)}</td>
          <td>{(row.dense_rss_kib / 1024).toFixed(0)} / {(row.matrix_free_rss_kib / 1024).toFixed(0)} MiB</td>
        </tr>)}</tbody></table>
    </section>}
    {reports.nucls && <section className="paper">
      <h2>NuCLS annotation inventory</h2>
      <p>{reports.nucls.anchors.toLocaleString()} anchors · {reports.nucls.rater_columns} rater columns</p>
      <p>{reports.nucls.raw_class_votes.toLocaleString()} class votes from {reports.nucls.patients} patients
        across {reports.nucls.sites} sites. The reference is inferred pathologist consensus.</p>
    </section>}
    {reports.complementarity && <section className="paper">
      <h2>Training and calibration</h2>
      <p>Exact predictive variance in the two-parameter information model.</p>
      <dl>{Object.entries(reports.complementarity.controlled_variance).map(([scenario, variance]) =>
        <div key={scenario}><dt>{scenario}</dt><dd>{variance}</dd></div>)}</dl>
    </section>}
    {reports.cps && <section className="paper">
      <h2>Exact partner search benchmark</h2>
      <p>100,000 candidates with direct target value · width 48 · simulated information matrices</p>
      <table><thead><tr><th>Search</th><th>Median query</th><th>Exact scores</th><th>Optimum recall</th></tr></thead>
        <tbody>{reports.cps.map(row => <tr key={row.method}><th>{names[row.method]}</th>
          <td>{row.median_query_ms.toFixed(2)} ms</td><td>{(100 * row.exact_scores_fraction).toFixed(2)}%</td>
          <td>{(100 * row.optimum_recall).toFixed(0)}%</td></tr>)}</tbody></table>
    </section>}
  </div>;
}

function PartnerLab() {
  const [scenario, setScenario] = useState("zero_target");
  const [budget, setBudget] = useState(3);
  const [result, setResult] = useState<PartnerResult>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function run(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setResult(undefined);
    setError("");
    try {
      setResult(await request<PartnerResult>("/api/partner-search", { scenario, budget }));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Partner search failed.");
    } finally {
      setBusy(false);
    }
  }
  return <section id="partners" className="paper laboratory">
    <h2>Calibration partner search</h2>
    <p>Compare exact searches for a fixed training action in a controlled information model.</p>
    <form onSubmit={run}>
      <label>Calibration action<select value={scenario} onChange={event => setScenario(event.target.value)}>
        <option value="zero_target">Zero direct target value</option>
        <option value="direct_target">Direct target value allowed</option>
      </select></label>
      <label>Pair budget<input type="number" required min={1} max={5} value={budget}
        onChange={event => setBudget(Number(event.target.value))} /></label>
      <button disabled={busy}>Compare partner searches</button>
    </form>
    {error && <p role="alert">{error}</p>}
    {result && <div className="session">
      {!result.dense || !result.screened ? <p role="status">No affordable calibration partner.</p> : <>
        <p>Training action costs {result.training_cost} unit and leaves a worst-target variance of {result.training_risk.toFixed(4)}.</p>
        <table><thead><tr><th>Search</th><th>Calibration partner</th><th>Total units</th>
          <th>Joint residual variance</th><th>Exact scores</th></tr></thead>
          <tbody>{([["Dense", result.dense], ["Screened", result.screened]] as [string, Partner][]).map(([method, row]) =>
            <tr key={method}><th>{method}</th><td>{row.index + 1}</td>
              <td>{result.training_cost + result.costs[row.index]} / {result.budget}</td>
              <td>{row.risk.toFixed(4)}</td><td>{row.evaluated}</td></tr>)}</tbody>
        </table>
      </>}
    </div>}
  </section>;
}

function App() {
  const [data, setData] = useState<Research>();
  const [history, setHistory] = useState<Replay[]>([]);
  const [current, setCurrent] = useState<Replay>();
  const [policy, setPolicy] = useState("entropy");
  const [budget, setBudget] = useState(4);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([request<Research>("/api/research"), request<Replay[]>("/api/replays")])
      .then(([research, sessions]) => { setData(research); setHistory(sessions); })
      .catch((reason: Error) => setError(reason.message));
  }, []);

  async function update(path: string, payload: object) {
    setBusy(true);
    setError("");
    try {
      const replay = await request<Replay>(path, payload);
      setCurrent(replay);
      setHistory(items => [replay, ...items.filter(item => item.id !== replay.id)]);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Replay failed");
    } finally {
      setBusy(false);
    }
  }

  function start(event: FormEvent) {
    event.preventDefault();
    void update("/api/replays", { policy, additional_units: budget });
  }

  const last = current?.rounds.at(-1);
  const dataset = data?.dataset;
  return <>
    <header className="site-header"><a className="wordmark" href="#">RIVA <span>AI</span></a>
      <nav aria-label="Workbench">{dataset && <><a href="#dataset">Data and model</a>
        <a href="#lab">Replay lab</a></>}<a href="#partners">Partner search</a><a href="#evidence">Evidence</a></nav></header>
    <main>
      <div className="intro"><div><h1>Research workbench</h1>
        <p>Annotation budgets, development-domain risk, and reproducible acquisition results.</p></div>
        <span className="scope">Development evaluation</span></div>
      {error && <p className="error" role="alert">{error}</p>}
      {!data && !error && <p role="status">Loading verified run artifacts…</p>}
      {data && !dataset && <p role="status">Acquisition replay requires verified OfficeHome artifacts.</p>}
      {dataset && data && <>
        <div className="overview" id="dataset">
          <section className="paper"><h2>OfficeHome dataset</h2>
            <p>{dataset.classes.length} classes · Held-out domain {dataset.held_out}</p>
            <table><thead><tr><th>Development domain</th><th>Replay pool</th><th>Outcome set</th></tr></thead>
              <tbody>{Object.entries(dataset.domains).map(([domain, counts]) =>
                <tr key={domain}><th>{domain}</th><td>{counts.pool.toLocaleString()}</td>
                  <td>{counts.outcome.toLocaleString()}</td></tr>)}</tbody></table>
          </section>
          <section className="paper"><h2>Loaded model</h2><p>{dataset.model}</p>
            <ScoreBars scores={data.model_domain_brier} />
            <p>Normalized Brier loss · lower is better</p>
          </section>
        </div>
        <section className="paper laboratory" id="lab">
          <div><h2>Acquisition replay</h2>
            <p>Start from the saved {dataset.base_units}-unit model. Each replay buys one simulated label and refits.</p></div>
          <form onSubmit={start}>
            <label>Policy<select value={policy} onChange={event => setPolicy(event.target.value)}>
              {["random", "entropy", "entropy_full"].map(key => <option key={key} value={key}>{names[key]}</option>)}
            </select></label>
            <label>Additional label units<input type="number" required min={1}
              max={dataset.maximum_additional_units} value={budget} onChange={event => setBudget(Number(event.target.value))} /></label>
            <button disabled={busy}>Start replay</button>
          </form>
          {current && <div className="session">
            <div className="session-heading"><h3>{names[current.policy]} replay</h3>
              <span>{current.spent_additional_units} / {current.additional_units} added units</span></div>
            <ScoreBars scores={last?.domain_brier ?? current.initial_domain_brier} />
            {last && <p role="status">Purchased label <strong>{last.class_name}</strong> · {last.unit_cost} unit</p>}
            <div className="actions"><button disabled={busy || current.spent_additional_units >= current.additional_units}
              onClick={() => void update(`/api/replays/${current.id}/round`, { expected_round: current.rounds.length + 1 })}>
              {busy ? "Running…" : "Run acquisition round"}</button>
              <a href={`/api/replays/${current.id}/report`} download={`riva-replay-${current.id}.json`}>Download report</a></div>
          </div>}
          {history.length > 0 && <div className="history"><h3>Replay history</h3>
            {history.map(item => <button className="history-item" key={item.id} disabled={busy}
              aria-pressed={current?.id === item.id} onClick={() => setCurrent(item)}>
              {names[item.policy]} · {item.spent_additional_units}/{item.additional_units} units
            </button>)}</div>}
        </section>
      </>}
      {data && <>
        <PartnerLab />
        <section id="evidence"><h2 className="section-heading">Experiment evidence</h2><Reports reports={data.reports} /></section>
      </>}
    </main>
  </>;
}

createRoot(document.getElementById("root")!).render(<App />);
