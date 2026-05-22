// ============================================================
// App.jsx
// PURPOSE: Root component of the React application.
//          Sets up the overall layout with a sidebar navigation,
//          top header, and routes between Dashboard and Chat views.
//
// WHY REACT: Component-based architecture makes it easy to
//          build complex UIs from small, reusable pieces.
//          State management keeps UI in sync with API data.
// ============================================================

import React, { useState, useEffect } from 'react';
import Dashboard from './components/Dashboard';
import ChatPanel from './components/ChatPanel';
import './App.css';

function App() {
  // activeView controls which panel is shown: "dashboard" or "chat"
  const [activeView, setActiveView] = useState('dashboard');

  // stats holds the KPI data fetched from the backend
  const [stats, setStats] = useState(null);

  // Fetch dashboard stats on initial load
  useEffect(() => {
    fetch('http://localhost:8001/api/stats')
      .then(res => res.json())
      .then(data => setStats(data))
      .catch(err => console.error('Stats fetch error:', err));
  }, []);

  return (
    <div className="app-container">

      {/* ---- SIDEBAR NAVIGATION ---- */}
      <aside className="sidebar">
        <div className="sidebar-logo">
          <span className="logo-icon">🚁</span>
          <div className="logo-text">
            <span className="logo-title">DroneLogix</span>
            <span className="logo-sub">AI Platform</span>
          </div>
        </div>

        <nav className="sidebar-nav">
          <button
            className={`nav-item ${activeView === 'dashboard' ? 'active' : ''}`}
            onClick={() => setActiveView('dashboard')}
          >
            <span className="nav-icon">📊</span>
            <span>Dashboard</span>
          </button>
          <button
            className={`nav-item ${activeView === 'chat' ? 'active' : ''}`}
            onClick={() => setActiveView('chat')}
          >
            <span className="nav-icon">🤖</span>
            <span>AI Assistant</span>
          </button>
        </nav>

        {/* Mini KPI strip in sidebar */}
        {stats && (
          <div className="sidebar-stats">
            <div className="sidebar-stat">
              <span className="stat-num">{stats.total_shipments}</span>
              <span className="stat-lbl">Shipments</span>
            </div>
            <div className="sidebar-stat danger">
              <span className="stat-num">{stats.delayed_shipments}</span>
              <span className="stat-lbl">Delayed</span>
            </div>
            <div className="sidebar-stat warning">
              <span className="stat-num">{stats.high_risk_shipments}</span>
              <span className="stat-lbl">High Risk</span>
            </div>
            <div className="sidebar-stat success">
              <span className="stat-num">{stats.drone_eligible}</span>
              <span className="stat-lbl">Drone Ready</span>
            </div>
          </div>
        )}

        <div className="sidebar-footer">
          <span className="ai-badge">⚡ Powered by GPT-4o</span>
          <span className="ai-badge">🔗 LangGraph</span>
        </div>
      </aside>

      {/* ---- MAIN CONTENT AREA ---- */}
      <main className="main-content">

        {/* Top Header Bar */}
        <header className="top-header">
          <div className="header-left">
            <h1 className="header-title">
              {activeView === 'dashboard' ? '📦 Shipment Control Center' : '🤖 AI Logistics Assistant'}
            </h1>
            <span className="header-sub">
              Real-time predictive analytics · Drone-first delivery · Multi-agent AI
            </span>
          </div>
          <div className="header-right">
            <div className="status-dot"></div>
            <span className="status-text">System Online</span>
            <span className="time-badge">
              {new Date().toLocaleTimeString('en-IN', { timeZone: 'Asia/Kolkata', hour: '2-digit', minute: '2-digit' })} IST
            </span>
          </div>
        </header>

        {/* Render active view */}
        <div className="content-body">
          {activeView === 'dashboard' && <Dashboard stats={stats} />}
          {activeView === 'chat' && <ChatPanel />}
        </div>
      </main>

    </div>
  );
}

export default App;
