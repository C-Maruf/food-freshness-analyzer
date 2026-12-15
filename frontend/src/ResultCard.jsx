const COLORS = { Fresh: "#2f9e44", Aging: "#e8a317", Spoiled: "#d6336c" };

const pct = (x) => `${Math.round(x * 100)}%`;

export default function ResultCard({ result }) {
  const { label, confidence, probabilities, dark_spots, mode, notes } = result;
  return (
    <section className="card">
      <div className="verdict" style={{ color: COLORS[label] }}>
        {label}
        <span className="conf">{pct(confidence)} confident</span>
      </div>

      <div className="bars">
        {Object.entries(probabilities).map(([name, p]) => (
          <div className="bar-row" key={name}>
            <span className="bar-label">{name}</span>
            <div className="bar">
              <div className="fill" style={{ width: pct(p), background: COLORS[name] }} />
            </div>
            <span className="bar-val">{pct(p)}</span>
          </div>
        ))}
      </div>

      <p className="spots">
        Dark spots cover <strong>{(dark_spots.coverage * 100).toFixed(1)}%</strong> of the fruit
        {" "}({dark_spots.count} {dark_spots.count === 1 ? "region" : "regions"}).
      </p>

      {notes?.map((n) => <p className="note" key={n}>{n}</p>)}
      <p className="mode">Mode: {mode === "model" ? "MobileNetV2 model" : "dark-spot heuristic"}</p>
    </section>
  );
}
