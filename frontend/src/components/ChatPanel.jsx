// ============================================================
// ChatPanel.jsx
// PURPOSE: AI chat interface where logistics planners can
//          ask natural language questions. Displays the full
//          multi-agent response with risk scores, drone
//          recommendations, and mitigation plans.
//
// FEATURES:
//   - Message history with user/AI bubbles
//   - Real-time loading state while AI processes
//   - Rich response cards showing risk score, drone model,
//     guardrail status, and mitigation plan
//   - Quick-prompt suggestions for common queries
// ============================================================

import React, { useState, useRef, useEffect } from 'react';

// ---- Quick prompt suggestions ----
const QUICK_PROMPTS = [
  "What is the delay risk for shipment SHP-1001?",
  "Show me all high risk shipments",
  "Which shipments are drone eligible?",
  "What are the main delay factors today?",
  "Analyze shipment SHP-1010 and suggest mitigation",
];

// ---- Risk Score Gauge component ----
function RiskGauge({ score, label }) {
  const getColor = (s) => {
    if (s >= 75) return '#dc2626';
    if (s >= 50) return '#f97316';
    if (s >= 25) return '#f59e0b';
    return '#10b981';
  };
  const color = getColor(score);
  const circumference = 2 * Math.PI * 40;
  const strokeDash = (score / 100) * circumference;

  return (
    <div className="risk-gauge">
      <svg width="100" height="100" viewBox="0 0 100 100">
        {/* Background circle */}
        <circle cx="50" cy="50" r="40" fill="none" stroke="#e5e7eb" strokeWidth="8" />
        {/* Risk arc */}
        <circle
          cx="50" cy="50" r="40"
          fill="none"
          stroke={color}
          strokeWidth="8"
          strokeDasharray={`${strokeDash} ${circumference}`}
          strokeLinecap="round"
          transform="rotate(-90 50 50)"
          style={{ transition: 'stroke-dasharray 0.6s ease' }}
        />
        <text x="50" y="46" textAnchor="middle" fontSize="18" fontWeight="bold" fill={color}>{score}</text>
        <text x="50" y="60" textAnchor="middle" fontSize="9" fill="#6b7280">/ 100</text>
      </svg>
      <div className="gauge-label" style={{ color }}>{label}</div>
    </div>
  );
}

// ---- Drone Model Badge ----
function DroneModelBadge({ model, score }) {
  const styles = {
    PURE_DRONE:   { bg: '#d1fae5', color: '#065f46', icon: '🚁', text: 'Pure Drone' },
    HYBRID:       { bg: '#dbeafe', color: '#1e40af', icon: '🔄', text: 'Hybrid' },
    TRADITIONAL:  { bg: '#f3f4f6', color: '#374151', icon: '🚛', text: 'Traditional' },
    UNKNOWN:      { bg: '#f3f4f6', color: '#374151', icon: '❓', text: 'Unknown' },
  };
  const s = styles[model] || styles['UNKNOWN'];
  return (
    <div className="drone-badge" style={{ background: s.bg, color: s.color }}>
      <span className="drone-badge-icon">{s.icon}</span>
      <div>
        <div className="drone-badge-title">{s.text} Delivery</div>
        <div className="drone-badge-score">Feasibility: {score}/100</div>
      </div>
    </div>
  );
}

// ---- Live Weather MCP Card ----
function WeatherMcpCard({ weather }) {
  if (!weather || !weather.route_weather_alert) return null;

  const alertColor = {
    GREEN: '#10b981',
    YELLOW: '#f59e0b',
    ORANGE: '#f97316',
    RED: '#ef4444'
  }[weather.route_weather_alert] || '#94a3b8';

  return (
    <div className="data-card">
      <div className="data-card-title">🌤️ Weather MCP Live Tool</div>
      <div style={{ fontSize: '13px', color: '#e2e8f0', fontWeight: 700 }}>
        Route Alert: <span style={{ color: alertColor }}>{weather.route_weather_alert}</span>
        <span style={{ color: '#64748b' }}> · Risk {weather.route_weather_risk_score}/100</span>
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px', marginTop: '8px' }}>
        {[weather.origin, weather.destination].filter(Boolean).map((point, i) => (
          <div key={i} style={{ background: '#1e293b', borderRadius: '8px', padding: '8px' }}>
            <div style={{ fontSize: '11px', color: '#64748b', textTransform: 'uppercase' }}>{point.role}</div>
            <div style={{ fontSize: '12px', color: '#f1f5f9', fontWeight: 700 }}>{point.city}</div>
            <div style={{ fontSize: '11px', color: '#94a3b8', marginTop: '3px' }}>
              {point.condition} · {point.temperature_c}°C · Wind {point.wind_kmph} km/h
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

// ---- Compliance Badge ----
function ComplianceBadge({ status, violations, summary }) {
  const styles = {
    COMPLIANT:     { bg: 'rgba(16,185,129,0.1)', color: '#10b981', border: 'rgba(16,185,129,0.3)', icon: '⚖️ ✅', label: 'DGCA Compliant' },
    NON_COMPLIANT: { bg: 'rgba(239,68,68,0.1)',  color: '#ef4444', border: 'rgba(239,68,68,0.3)',  icon: '⚖️ 🚫', label: 'DGCA Non-Compliant' },
    CONDITIONAL:   { bg: 'rgba(245,158,11,0.1)', color: '#f59e0b', border: 'rgba(245,158,11,0.3)', icon: '⚖️ ⚠️', label: 'DGCA Conditional' },
    UNKNOWN:       { bg: 'rgba(100,116,139,0.1)', color: '#94a3b8', border: 'rgba(100,116,139,0.3)', icon: '⚖️ ❓', label: 'Compliance Unknown' },
  };
  const s = styles[status] || styles['UNKNOWN'];
  return (
    <div style={{ padding: '8px 12px', borderRadius: '8px', fontSize: '12px', fontWeight: '600',
                  background: s.bg, color: s.color, border: `1px solid ${s.border}`, marginTop: '4px' }}>
      <div>{s.icon} DGCA Regulatory Status: <strong>{s.label}</strong></div>
      {violations && violations.length > 0 && (
        <ul style={{ marginTop: '6px', listStyle: 'none', paddingLeft: '0' }}>
          {violations.map((v, i) => <li key={i} style={{ fontSize: '11px', marginTop: '3px', color: '#fca5a5' }}>{v}</li>)}
        </ul>
      )}
    </div>
  );
}

// ---- Guardrail Status ----
function GuardrailStatus({ passed, issues }) {
  return (
    <div className={`guardrail-status ${passed ? 'passed' : 'flagged'}`}>
      <span>{passed ? '✅ Guardrails Passed' : '⚠️ Guardrails Flagged'}</span>
      {!passed && issues.length > 0 && (
        <ul className="guardrail-issues">
          {issues.map((issue, i) => <li key={i}>{issue}</li>)}
        </ul>
      )}
    </div>
  );
}

// ---- AI Response Card ----
function AiResponseCard({ message }) {
  const [showDetails, setShowDetails] = useState(false);
  const data = message.data;

  return (
    <div className="ai-message">
      <div className="ai-avatar">🤖</div>
      <div className="ai-bubble">

        {/* Main response text */}
        <div className="ai-response-text">
          {message.text.split('\n').map((line, i) => (
            <p key={i} style={{ margin: '4px 0' }}>{line}</p>
          ))}
        </div>

        {/* Rich data cards — only shown if data exists */}
        {data && (
          <div className="ai-data-cards">

            {/* Risk + Drone row */}
            <div className="data-cards-row">
              <div className="data-card">
                <div className="data-card-title">Delay Risk</div>
                <RiskGauge score={data.risk_score} label={data.risk_label} />
              </div>
              <div className="data-card">
                <div className="data-card-title">Delivery Mode</div>
                <DroneModelBadge model={data.drone_model} score={data.drone_score} />
                <p className="drone-rec-text">{data.drone_recommendation}</p>
              </div>
            </div>

            <WeatherMcpCard weather={data.live_weather} />

            {/* Delay factors */}
            {data.delay_factors && data.delay_factors.length > 0 && (
              <div className="data-card factors-card">
                <div className="data-card-title">⚡ Delay Factors</div>
                <ul className="factors-list">
                  {data.delay_factors.map((f, i) => <li key={i}>{f}</li>)}
                </ul>
              </div>
            )}

            {/* Expand/collapse mitigation plan */}
            {data.mitigation_plan && (
              <div className="data-card mitigation-card">
                <button
                  className="mitigation-toggle"
                  onClick={() => setShowDetails(!showDetails)}
                >
                  {showDetails ? '▼' : '▶'} Mitigation Plan
                </button>
                {showDetails && (
                  <pre className="mitigation-text">{data.mitigation_plan}</pre>
                )}
              </div>
            )}

            {/* Compliance status */}
            <ComplianceBadge
              status={data.compliance_status}
              violations={data.compliance_violations || []}
              summary={data.compliance_summary}
            />

            {/* Guardrail status */}
            <GuardrailStatus
              passed={data.guardrail_passed}
              issues={data.guardrail_issues || []}
            />
          </div>
        )}
      </div>
    </div>
  );
}

// ============================================================
// MAIN CHAT PANEL COMPONENT
// ============================================================

export default function ChatPanel() {
  const [messages, setMessages] = useState([
    {
      id: 0,
      role: 'ai',
      text: "Hello! I'm your AI Logistics Assistant powered by a 7-agent pipeline. I can analyze shipment delays, assess drone viability, and generate mitigation plans. Ask me about any shipment like **SHP-1001** or ask general questions about your fleet!",
      data: null
    }
  ]);

  const [inputValue, setInputValue] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const messagesEndRef = useRef(null);

  // Auto-scroll to latest message
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Send message to FastAPI backend
  const sendMessage = async (query) => {
    if (!query.trim() || isLoading) return;

    const userMessage = {
      id: messages.length,
      role: 'user',
      text: query,
      data: null
    };

    setMessages(prev => [...prev, userMessage]);
    setInputValue('');
    setIsLoading(true);

    try {
      const response = await fetch('http://localhost:8001/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query })
      });

      if (!response.ok) {
        throw new Error(`HTTP error: ${response.status}`);
      }

      const data = await response.json();

      const aiMessage = {
        id: messages.length + 1,
        role: 'ai',
        text: data.response || 'No response generated.',
        data: data   // Full data for rich cards
      };

      setMessages(prev => [...prev, aiMessage]);

    } catch (error) {
      const errorMessage = {
        id: messages.length + 1,
        role: 'ai',
        text: `❌ Error: ${error.message}. Please ensure the backend is running on port 8000.`,
        data: null
      };
      setMessages(prev => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage(inputValue);
    }
  };

  return (
    <div className="chat-panel">

      {/* ---- AGENT PIPELINE INDICATOR ---- */}
      <div className="pipeline-indicator">
        <span className="pipeline-title">🔗 Agent Pipeline</span>
        {['Shipment DB', 'Weather MCP', 'Route RAG', 'Drone Compliance', 'Drone Analysis', 'Risk Score', 'Mitigation', 'Guardrail'].map((step, i) => (
          <React.Fragment key={step}>
            <span className="pipeline-step">{step}</span>
            {i < 7 && <span className="pipeline-arrow">→</span>}
          </React.Fragment>
        ))}
      </div>

      {/* ---- MESSAGES AREA ---- */}
      <div className="messages-area">
        {messages.map(msg => (
          msg.role === 'user' ? (
            <div key={msg.id} className="user-message">
              <div className="user-bubble">{msg.text}</div>
              <div className="user-avatar">👤</div>
            </div>
          ) : (
            <AiResponseCard key={msg.id} message={msg} />
          )
        ))}

        {/* Loading animation while AI processes */}
        {isLoading && (
          <div className="ai-message">
            <div className="ai-avatar">🤖</div>
            <div className="ai-bubble loading-bubble">
              <div className="agent-progress">
                <span className="agent-step">🔍 Querying shipment database...</span>
                <span className="agent-step">🌤️ Calling Weather MCP live tool...</span>
                <span className="agent-step">📚 Retrieving route/traffic RAG context...</span>
                <span className="agent-step">🚁 Assessing drone feasibility...</span>
                <span className="agent-step">📊 Computing delay risk score...</span>
                <span className="agent-step">🛡️ Generating mitigation plan...</span>
                <span className="agent-step">✅ Validating with guardrails...</span>
              </div>
              <div className="typing-dots">
                <span></span><span></span><span></span>
              </div>
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* ---- QUICK PROMPTS ---- */}
      <div className="quick-prompts">
        <span className="quick-label">💡 Quick queries:</span>
        {QUICK_PROMPTS.map((prompt, i) => (
          <button
            key={i}
            className="quick-btn"
            onClick={() => sendMessage(prompt)}
            disabled={isLoading}
          >
            {prompt}
          </button>
        ))}
      </div>

      {/* ---- INPUT BAR ---- */}
      <div className="input-bar">
        <textarea
          className="chat-input"
          placeholder="Ask about any shipment... e.g. 'What is the delay risk for SHP-1042?'"
          value={inputValue}
          onChange={e => setInputValue(e.target.value)}
          onKeyDown={handleKeyDown}
          rows={2}
          disabled={isLoading}
        />
        <button
          className="send-btn"
          onClick={() => sendMessage(inputValue)}
          disabled={isLoading || !inputValue.trim()}
        >
          {isLoading ? '⏳' : '🚀 Send'}
        </button>
      </div>

    </div>
  );
}
