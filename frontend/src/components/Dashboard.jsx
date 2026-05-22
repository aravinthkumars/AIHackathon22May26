// ============================================================
// Dashboard.jsx
// PURPOSE: Main dashboard view showing KPI cards, shipment
//          table with risk indicators, and mode distribution.
//          This is the "command center" for logistics planners.
// ============================================================

import React, { useState, useEffect } from 'react';

// ---- RISK BADGE component ----
// Displays a colored badge based on risk level
function RiskBadge({ level }) {
  const colors = {
    LOW:      { bg: '#d1fae5', color: '#065f46', label: '🟢 LOW' },
    MEDIUM:   { bg: '#fef3c7', color: '#92400e', label: '🟡 MEDIUM' },
    HIGH:     { bg: '#fee2e2', color: '#991b1b', label: '🔴 HIGH' },
    CRITICAL: { bg: '#fce7f3', color: '#9d174d', label: '🚨 CRITICAL' },
  };
  const style = colors[level] || colors['LOW'];
  return (
    <span style={{
      background: style.bg,
      color: style.color,
      padding: '2px 8px',
      borderRadius: '12px',
      fontSize: '11px',
      fontWeight: '600'
    }}>
      {style.label}
    </span>
  );
}

// ---- STATUS BADGE component ----
function StatusBadge({ status }) {
  const colors = {
    IN_TRANSIT:        { bg: '#dbeafe', color: '#1e40af' },
    DELAYED:           { bg: '#fee2e2', color: '#991b1b' },
    DELIVERED:         { bg: '#d1fae5', color: '#065f46' },
    AT_HUB:            { bg: '#fef3c7', color: '#92400e' },
    OUT_FOR_DELIVERY:  { bg: '#ede9fe', color: '#5b21b6' },
  };
  const style = colors[status] || { bg: '#f3f4f6', color: '#374151' };
  return (
    <span style={{
      background: style.bg,
      color: style.color,
      padding: '2px 8px',
      borderRadius: '12px',
      fontSize: '11px',
      fontWeight: '600'
    }}>
      {status?.replace('_', ' ')}
    </span>
  );
}

// ---- MODE ICON helper ----
function ModeIcon({ mode }) {
  const icons = { DRONE: '🚁', ROAD: '🚛', AIR: '✈️', RAIL: '🚂' };
  return <span title={mode}>{icons[mode] || '📦'}</span>;
}

// ---- KPI CARD component ----
function KpiCard({ icon, label, value, color, sub }) {
  return (
    <div className="kpi-card" style={{ borderLeft: `4px solid ${color}` }}>
      <div className="kpi-icon" style={{ color }}>{icon}</div>
      <div className="kpi-body">
        <div className="kpi-value" style={{ color }}>{value}</div>
        <div className="kpi-label">{label}</div>
        {sub && <div className="kpi-sub">{sub}</div>}
      </div>
    </div>
  );
}

// ============================================================
// MAIN DASHBOARD COMPONENT
// ============================================================

export default function Dashboard({ stats }) {
  const [shipments, setShipments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState('ALL');
  const [searchTerm, setSearchTerm] = useState('');

  // Fetch all shipments on component mount
  useEffect(() => {
    fetch('http://localhost:8001/api/shipments?limit=50')
      .then(res => res.json())
      .then(data => {
        setShipments(data.shipments || []);
        setLoading(false);
      })
      .catch(err => {
        console.error('Shipments fetch error:', err);
        setLoading(false);
      });
  }, []);

  // Filter shipments based on active tab and search term
  const filteredShipments = shipments.filter(s => {
    const matchesFilter =
      filter === 'ALL' ||
      s.risk_level === filter ||
      s.status === filter;
    const matchesSearch =
      searchTerm === '' ||
      s.id.toLowerCase().includes(searchTerm.toLowerCase()) ||
      s.origin.toLowerCase().includes(searchTerm.toLowerCase()) ||
      s.destination.toLowerCase().includes(searchTerm.toLowerCase());
    return matchesFilter && matchesSearch;
  });

  return (
    <div className="dashboard">

      {/* ---- KPI CARDS ROW ---- */}
      {stats && (
        <div className="kpi-row">
          <KpiCard icon="📦" label="Total Shipments" value={stats.total_shipments} color="#3b82f6" sub="Active fleet" />
          <KpiCard icon="🚨" label="Delayed" value={stats.delayed_shipments} color="#ef4444" sub="Needs attention" />
          <KpiCard icon="⚠️" label="High Risk" value={stats.high_risk_shipments} color="#f97316" sub="Predictive alerts" />
          <KpiCard icon="🚁" label="Drone Ready" value={stats.drone_eligible} color="#10b981" sub="Eligible shipments" />
          <KpiCard icon="✅" label="On-Time %" value={`${stats.on_time_percentage}%`} color="#8b5cf6" sub="Performance KPI" />
        </div>
      )}

      {/* ---- RISK DISTRIBUTION BAR ---- */}
      {stats?.risk_distribution && (
        <div className="risk-bar-section">
          <h3 className="section-title">📊 Risk Distribution</h3>
          <div className="risk-bars">
            {Object.entries(stats.risk_distribution).map(([level, count]) => {
              const colors = { LOW: '#10b981', MEDIUM: '#f59e0b', HIGH: '#ef4444', CRITICAL: '#7c3aed' };
              const total = stats.total_shipments;
              const pct = ((count / total) * 100).toFixed(0);
              return (
                <div key={level} className="risk-bar-item">
                  <span className="risk-bar-label">{level}</span>
                  <div className="risk-bar-track">
                    <div
                      className="risk-bar-fill"
                      style={{ width: `${pct}%`, background: colors[level] || '#6b7280' }}
                    />
                  </div>
                  <span className="risk-bar-count">{count} ({pct}%)</span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* ---- SHIPMENT TABLE ---- */}
      <div className="table-section">
        <div className="table-header">
          <h3 className="section-title">🗂️ Live Shipment Tracker</h3>
          <div className="table-controls">
            {/* Search input */}
            <input
              type="text"
              placeholder="🔍 Search shipment, city..."
              value={searchTerm}
              onChange={e => setSearchTerm(e.target.value)}
              className="search-input"
            />
            {/* Filter tabs */}
            <div className="filter-tabs">
              {['ALL', 'HIGH', 'CRITICAL', 'DELAYED', 'IN_TRANSIT'].map(f => (
                <button
                  key={f}
                  className={`filter-tab ${filter === f ? 'active' : ''}`}
                  onClick={() => setFilter(f)}
                >
                  {f.replace('_', ' ')}
                </button>
              ))}
            </div>
          </div>
        </div>

        {loading ? (
          <div className="loading-state">⏳ Loading shipment data...</div>
        ) : (
          <div className="table-wrapper">
            <table className="shipment-table">
              <thead>
                <tr>
                  <th>Shipment ID</th>
                  <th>Route</th>
                  <th>Mode</th>
                  <th>Carrier</th>
                  <th>Weight (kg)</th>
                  <th>Status</th>
                  <th>Risk Level</th>
                  <th>Alerts</th>
                  <th>Drone</th>
                </tr>
              </thead>
              <tbody>
                {filteredShipments.map(s => (
                  <tr key={s.id} className={s.risk_level === 'CRITICAL' ? 'row-critical' : s.risk_level === 'HIGH' ? 'row-high' : ''}>
                    <td className="shipment-id">{s.id}</td>
                    <td className="route-cell">
                      <span className="origin">{s.origin}</span>
                      <span className="arrow"> → </span>
                      <span className="dest">{s.destination}</span>
                      <div className="distance-sub">{s.distance_km} km</div>
                    </td>
                    <td><ModeIcon mode={s.mode} /> {s.mode}</td>
                    <td>{s.carrier}</td>
                    <td>{s.weight_kg}</td>
                    <td><StatusBadge status={s.status} /></td>
                    <td><RiskBadge level={s.risk_level} /></td>
                    <td className="alerts-cell">
                      {s.weather_flag ? <span title="Weather alert" className="alert-chip weather">⛈️ Weather</span> : null}
                      {s.traffic_flag ? <span title="Traffic alert" className="alert-chip traffic">🚦 Traffic</span> : null}
                    </td>
                    <td>
                      {s.drone_eligible
                        ? <span className="drone-yes">🚁 Yes</span>
                        : <span className="drone-no">✗ No</span>
                      }
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {filteredShipments.length === 0 && (
              <div className="no-results">No shipments match the current filter.</div>
            )}
          </div>
        )}
      </div>

      {/* ---- MODE DISTRIBUTION ---- */}
      {stats?.mode_distribution && (
        <div className="mode-section">
          <h3 className="section-title">🚁 Delivery Mode Split</h3>
          <div className="mode-cards">
            {Object.entries(stats.mode_distribution).map(([mode, count]) => {
              const icons = { DRONE: '🚁', ROAD: '🚛', AIR: '✈️', RAIL: '🚂' };
              const colors = { DRONE: '#10b981', ROAD: '#3b82f6', AIR: '#8b5cf6', RAIL: '#f59e0b' };
              return (
                <div key={mode} className="mode-card" style={{ borderTop: `3px solid ${colors[mode] || '#6b7280'}` }}>
                  <span className="mode-card-icon">{icons[mode] || '📦'}</span>
                  <span className="mode-card-count" style={{ color: colors[mode] || '#6b7280' }}>{count}</span>
                  <span className="mode-card-label">{mode}</span>
                </div>
              );
            })}
          </div>
        </div>
      )}

    </div>
  );
}
