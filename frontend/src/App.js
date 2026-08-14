<div className="section-card">
  <div className="panel-subtitle">LIVE SATELLITE ANALYSIS</div>

  <div style={{ marginTop: 6 }}>
    <h3 className="panel-title">Live Model Comparison</h3>
    <p className="panel-subtitle">
      Same Sentinel-2 evidence evaluated across five detection methods
    </p>
  </div>

  <div
    style={{
      marginTop: 14,
      display: "flex",
      alignItems: "center",
      justifyContent: "space-between",
      gap: 12,
      flexWrap: "wrap",
    }}
  >
    <div>
      <div
        style={{
          color: "#94a3b8",
          fontSize: 11,
          textTransform: "uppercase",
          letterSpacing: 0.7,
        }}
      >
        Consensus
      </div>

      <div
        style={{
          fontSize: 21,
          fontWeight: 800,
          marginTop: 2,
        }}
      >
        {comparisonData?.consensus?.mining_votes ?? 0}/
        {comparisonData?.consensus?.total_votes ?? 5} Mining Votes
      </div>
    </div>

    <div
      className={`risk-pill ${
        (comparisonData?.consensus?.mining_votes ?? 0) >= 4
          ? "risk-critical"
          : (comparisonData?.consensus?.mining_votes ?? 0) >= 3
          ? "risk-high"
          : (comparisonData?.consensus?.mining_votes ?? 0) >= 2
          ? "risk-medium"
          : "risk-low"
      }`}
    >
      {(comparisonData?.consensus?.mining_votes ?? 0) >= 4
        ? "Strong Mining Signal"
        : (comparisonData?.consensus?.mining_votes ?? 0) >= 3
        ? "Mining Signal"
        : (comparisonData?.consensus?.mining_votes ?? 0) >= 2
        ? "Mixed Evidence"
        : "Low Mining Signal"}
    </div>
  </div>

  <div className="divider" />

  <div className="model-stack">
    {comparisonData?.models &&
      Object.entries(comparisonData.models).map(([key, model]) => {
        const probability = Number(
          model.mining_probability ?? model.score ?? 0
        );

        const mining = model.prediction === "MINING";

        return (
          <div
            className={`model-card ${model.best_model ? "best" : ""}`}
            key={key}
          >
            <div className="model-topline">
              <div>
                <div className="model-name">
                  {model.display_name || model.name || key}
                </div>

                <div className="model-type">
                  {model.description || model.method || "Detection method"}
                </div>
              </div>

              {model.best_model && (
                <span className="risk-pill risk-low">
                  Best Validation
                </span>
              )}
            </div>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "1.15fr 1fr",
                gap: 12,
                alignItems: "end",
                marginTop: 14,
              }}
            >
              <div>
                <div className="metric-label">
                  Live Mining Probability
                </div>

                <div
                  className={`model-score ${
                    mining ? "mining" : "safe"
                  }`}
                >
                  {probability.toFixed(1)}
                  <span
                    style={{
                      fontSize: 15,
                      marginLeft: 2,
                      opacity: 0.7,
                    }}
                  >
                    %
                  </span>
                </div>

                <div
                  className={`model-decision ${
                    mining ? "decision-mining" : "decision-safe"
                  }`}
                >
                  {mining ? "MINING" : "NOT MINING"}
                </div>
              </div>

              <div>
                <div className="metric-label">
                  Validation Performance
                </div>

                <div className="validation-row">
                  <div className="validation-item">
                    <span className="validation-label">
                      Accuracy
                    </span>
                    <span className="validation-value">
                      {model.metrics?.accuracy != null
                        ? `${Number(model.metrics.accuracy).toFixed(1)}%`
                        : "—"}
                    </span>
                  </div>

                  <div className="validation-item">
                    <span className="validation-label">
                      F1 Score
                    </span>
                    <span className="validation-value">
                      {model.metrics?.f1 != null
                        ? `${Number(model.metrics.f1).toFixed(1)}%`
                        : "—"}
                    </span>
                  </div>

                  <div className="validation-item">
                    <span className="validation-label">
                      ROC-AUC
                    </span>
                    <span className="validation-value">
                      {model.metrics?.auc != null
                        ? Number(model.metrics.auc).toFixed(3)
                        : "—"}
                    </span>
                  </div>
                </div>
              </div>
            </div>

            <div
              style={{
                height: 6,
                borderRadius: 999,
                background: "rgba(148,163,184,0.10)",
                overflow: "hidden",
                marginTop: 14,
              }}
            >
              <div
                style={{
                  width: `${Math.min(100, Math.max(0, probability))}%`,
                  height: "100%",
                  borderRadius: 999,
                  background: mining ? "#fb7185" : "#34d399",
                  transition: "width .3s ease",
                }}
              />
            </div>
          </div>
        );
      })}
  </div>
</div>
export default App;