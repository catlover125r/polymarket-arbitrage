"""
Dashboard Server
=================

FastAPI-based web server for the trading dashboard.
"""

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger(__name__)


class DashboardState:
    """Holds the current state for the dashboard."""
    
    def __init__(self):
        self.markets: dict = {}
        self.opportunities: list = []
        self.signals: list = []
        self.orders: list = []
        self.trades: list = []
        self.portfolio: dict = {}
        self.risk: dict = {}
        self.stats: dict = {}
        self.timing: dict = {}  # Opportunity timing stats
        self.operational: dict = {}  # Operational stats
        self.is_running: bool = False
        self.mode: str = "dry_run"
        self.last_update: datetime = datetime.utcnow()
        self.started_at: datetime = datetime.utcnow()
        
        # Cross-platform (Polymarket + Kalshi)
        self.cross_platform: dict = {
            "enabled": False,
            "kalshi_markets": 0,
            "polymarket_markets": 0,
            "matched_pairs": 0,
            "kalshi_orderbooks": 0,  # Number of Kalshi orderbooks fetched
            "cross_opportunities": [],
            "matched_pairs_data": [],  # Detailed data for display
            "matching_progress": 0,  # Percentage of matching complete
            "matching_checked": 0,  # Number of comparisons done
            "matching_total": 0,  # Total comparisons to do
            "matching_status": "idle",  # idle, matching, complete
        }
        
        # WebSocket connections
        self._connections: list[WebSocket] = []
    
    def to_dict(self) -> dict:
        """Convert state to dictionary for JSON serialization."""
        uptime = (datetime.utcnow() - self.started_at).total_seconds()
        return {
            "markets": self.markets,
            "opportunities": self.opportunities[-50:],  # Last 50
            "signals": self.signals[-50:],
            "orders": self.orders,
            "trades": self.trades[-100:],  # Last 100
            "portfolio": self.portfolio,
            "risk": self.risk,
            "stats": self.stats,
            "timing": self.timing,  # Opportunity timing stats
            "operational": self.operational,  # Operational stats
            "cross_platform": self.cross_platform,  # Cross-platform arbitrage stats
            "is_running": self.is_running,
            "mode": self.mode,
            "last_update": self.last_update.isoformat(),
            "started_at": self.started_at.isoformat(),
            "uptime_seconds": uptime,
        }
    
    async def broadcast(self, data: dict) -> None:
        """Broadcast update to all connected WebSocket clients."""
        if not self._connections:
            return
        
        message = json.dumps(data)
        disconnected = []
        
        for ws in self._connections:
            try:
                await ws.send_text(message)
            except Exception:
                disconnected.append(ws)
        
        for ws in disconnected:
            self._connections.remove(ws)
    
    def add_opportunity(self, opportunity: dict) -> None:
        """Add a new opportunity."""
        opportunity["timestamp"] = datetime.utcnow().isoformat()
        self.opportunities.append(opportunity)
        if len(self.opportunities) > 200:
            self.opportunities = self.opportunities[-100:]
    
    def add_signal(self, signal: dict) -> None:
        """Add a new signal."""
        signal["timestamp"] = datetime.utcnow().isoformat()
        self.signals.append(signal)
        if len(self.signals) > 200:
            self.signals = self.signals[-100:]
    
    def add_trade(self, trade: dict) -> None:
        """Add a new trade."""
        trade["timestamp"] = datetime.utcnow().isoformat()
        self.trades.append(trade)
        if len(self.trades) > 500:
            self.trades = self.trades[-250:]
    
    def add_cross_platform_opportunity(self, opportunity: dict) -> None:
        """Add a cross-platform arbitrage opportunity."""
        opportunity["timestamp"] = datetime.utcnow().isoformat()
        self.cross_platform["cross_opportunities"].append(opportunity)
        if len(self.cross_platform["cross_opportunities"]) > 100:
            self.cross_platform["cross_opportunities"] = self.cross_platform["cross_opportunities"][-50:]
    
    def update_cross_platform_stats(
        self,
        kalshi_markets: int,
        polymarket_markets: int,
        matched_pairs: int,
        enabled: bool = True,
        matched_pairs_data: list = None,
    ) -> None:
        """Update cross-platform statistics."""
        self.cross_platform["enabled"] = enabled
        self.cross_platform["kalshi_markets"] = kalshi_markets
        self.cross_platform["polymarket_markets"] = polymarket_markets
        self.cross_platform["matched_pairs"] = matched_pairs
        if matched_pairs_data is not None:
            self.cross_platform["matched_pairs_data"] = matched_pairs_data


# Global state
dashboard_state = DashboardState()


def _deep_merge(base: dict, updates: dict) -> None:
    """Recursively merge updates into base dict in-place."""
    for key, value in updates.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def create_app() -> FastAPI:
    """Create the FastAPI application."""
    app = FastAPI(
        title="Polymarket Arbitrage Dashboard",
        description="Live monitoring dashboard for the trading bot",
        version="1.0.0",
    )
    
    # Serve static files
    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    
    @app.get("/", response_class=HTMLResponse)
    async def index():
        """Serve the main dashboard page."""
        html_path = Path(__file__).parent / "templates" / "index.html"
        if html_path.exists():
            return html_path.read_text()
        return get_embedded_html()
    
    @app.get("/api/state")
    async def get_state():
        """Get current dashboard state."""
        return dashboard_state.to_dict()
    
    @app.get("/api/markets")
    async def get_markets():
        """Get current market data."""
        return {"markets": dashboard_state.markets}
    
    @app.get("/api/opportunities")
    async def get_opportunities():
        """Get recent opportunities."""
        return {"opportunities": dashboard_state.opportunities[-50:]}
    
    @app.get("/api/portfolio")
    async def get_portfolio():
        """Get portfolio state."""
        return dashboard_state.portfolio
    
    @app.get("/api/risk")
    async def get_risk():
        """Get risk metrics."""
        return dashboard_state.risk
    
    @app.get("/api/timing")
    async def get_timing():
        """Get opportunity timing statistics."""
        return dashboard_state.timing

    _config_path = Path(__file__).parent.parent / "config.yaml"

    @app.get("/api/config")
    async def get_config():
        """Return current config.yaml as JSON."""
        try:
            with open(_config_path) as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.post("/api/settings")
    async def save_settings(request: Request):
        """Merge posted settings into config.yaml."""
        try:
            updates = await request.json()
            with open(_config_path) as f:
                config = yaml.safe_load(f) or {}
            _deep_merge(config, updates)
            with open(_config_path, "w") as f:
                yaml.dump(config, f, default_flow_style=False, sort_keys=False)
            return {"success": True}
        except Exception as e:
            return JSONResponse({"success": False, "error": str(e)}, status_code=500)

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        """WebSocket endpoint for real-time updates."""
        await websocket.accept()
        dashboard_state._connections.append(websocket)
        
        try:
            # Send initial state
            await websocket.send_text(json.dumps({
                "type": "initial",
                "data": dashboard_state.to_dict()
            }))
            
            # Keep connection alive and receive any commands
            while True:
                try:
                    data = await asyncio.wait_for(
                        websocket.receive_text(),
                        timeout=30.0
                    )
                    # Handle any commands from client
                    msg = json.loads(data)
                    if msg.get("type") == "ping":
                        await websocket.send_text(json.dumps({"type": "pong"}))
                except asyncio.TimeoutError:
                    # Send heartbeat
                    await websocket.send_text(json.dumps({"type": "heartbeat"}))
                    
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.error(f"WebSocket error: {e}")
        finally:
            if websocket in dashboard_state._connections:
                dashboard_state._connections.remove(websocket)
    
    return app


def get_embedded_html() -> str:
    """Return embedded HTML for the dashboard."""
    return '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Arbitrage Dashboard</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-base:     #0a0a0d;
            --bg-surface:  #111116;
            --bg-raised:   #18181f;
            --bg-hover:    #1e1e27;
            --border:      rgba(255,255,255,0.07);
            --border-mid:  rgba(255,255,255,0.11);
            --text-1:      #e8e8ed;
            --text-2:      #8b8b9a;
            --text-3:      #4b5563;
            --green:       #22c55e;
            --green-dim:   rgba(34,197,94,0.12);
            --red:         #ef4444;
            --red-dim:     rgba(239,68,68,0.12);
            --blue:        #3b82f6;
            --blue-dim:    rgba(59,130,246,0.12);
            --amber:       #f59e0b;
            --amber-dim:   rgba(245,158,11,0.12);
            --purple:      #8b5cf6;
        }

        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

        body {
            font-family: 'Inter', system-ui, -apple-system, sans-serif;
            background: var(--bg-base);
            color: var(--text-1);
            font-size: 13px;
            line-height: 1.5;
            min-height: 100vh;
        }
        
        /* ── Layout ── */
        .topbar {
            height: 52px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 24px;
            border-bottom: 1px solid var(--border);
            background: var(--bg-surface);
            position: sticky;
            top: 0;
            z-index: 100;
        }
        .topbar-left { display: flex; align-items: center; gap: 20px; }
        .wordmark { font-size: 14px; font-weight: 700; color: var(--text-1); letter-spacing: -0.3px; }
        .wordmark span { color: var(--text-2); font-weight: 400; }

        .topbar-right { display: flex; align-items: center; gap: 12px; }

        .status-pill {
            display: flex; align-items: center; gap: 6px;
            padding: 4px 10px;
            border-radius: 6px;
            border: 1px solid var(--border-mid);
            font-size: 12px;
            font-weight: 500;
            color: var(--text-2);
        }
        .status-dot {
            width: 6px; height: 6px;
            border-radius: 50%;
            background: var(--text-3);
            flex-shrink: 0;
        }
        .status-dot.running { background: var(--green); }
        .status-dot.stopped { background: var(--red); }

        .mode-tag {
            padding: 3px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.4px;
            text-transform: uppercase;
        }
        .mode-tag.dry-run { background: var(--amber-dim); color: var(--amber); }
        .mode-tag.live    { background: var(--red-dim);   color: var(--red);   }

        .page { max-width: 1600px; margin: 0 auto; padding: 20px; display: flex; flex-direction: column; gap: 16px; }

        /* ── Stat bar ── */
        .stat-bar {
            display: grid;
            grid-template-columns: repeat(6, 1fr);
            gap: 1px;
            background: var(--border);
            border: 1px solid var(--border);
            border-radius: 8px;
            overflow: hidden;
        }
        .stat-cell {
            background: var(--bg-surface);
            padding: 14px 16px;
        }
        .stat-label {
            font-size: 11px;
            font-weight: 500;
            color: var(--text-2);
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 6px;
        }
        .stat-value {
            font-size: 20px;
            font-weight: 700;
            color: var(--text-1);
            line-height: 1;
        }
        .stat-value.pos { color: var(--green); }
        .stat-value.neg { color: var(--red); }
        .stat-value.neu { color: var(--blue); }

        /* ── Grid row ── */
        .row { display: grid; gap: 12px; }
        .row-2 { grid-template-columns: 1fr 1fr; }
        .row-3 { grid-template-columns: 1fr 1fr 1fr; }
        .row-4 { grid-template-columns: repeat(4, 1fr); }

        /* ── Card ── */
        .card {
            background: var(--bg-surface);
            border: 1px solid var(--border);
            border-radius: 8px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
        }
        .card-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 12px 16px;
            border-bottom: 1px solid var(--border);
            flex-shrink: 0;
        }
        .card-title {
            font-size: 12px;
            font-weight: 600;
            color: var(--text-2);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .card-meta {
            font-size: 11px;
            color: var(--text-3);
        }
        .card-body { padding: 0; flex: 1; overflow: hidden; }
        .card-body.pad { padding: 16px; }

        /* ── Table rows ── */
        .trow {
            display: grid;
            padding: 10px 16px;
            border-bottom: 1px solid var(--border);
            align-items: center;
            gap: 12px;
        }
        .trow:last-child { border-bottom: none; }
        .trow:hover { background: var(--bg-raised); }

        .opp-row { grid-template-columns: 80px 1fr 60px 80px; }
        .activity-row { grid-template-columns: 8px 1fr 70px; align-items: start; gap: 10px; }
        .market-row { grid-template-columns: 1fr 80px 60px 50px; }
        .timing-row { grid-template-columns: 1fr 70px 50px; }

        .scroll-body { overflow-y: auto; max-height: 320px; }
        .scroll-body-lg { overflow-y: auto; max-height: 420px; }

        /* ── Type tags ── */
        .tag {
            display: inline-block;
            padding: 2px 6px;
            border-radius: 4px;
            font-size: 10px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.3px;
            white-space: nowrap;
        }
        .tag-long    { background: var(--green-dim); color: var(--green); }
        .tag-short   { background: var(--red-dim);   color: var(--red);   }
        .tag-mm      { background: var(--blue-dim);  color: var(--blue);  }
        .tag-cross   { background: var(--amber-dim); color: var(--amber); }
        .tag-neutral { background: var(--bg-raised); color: var(--text-2); }

        .cat-tag {
            display: inline-block;
            padding: 2px 5px;
            border-radius: 3px;
            font-size: 10px;
            font-weight: 600;
            text-transform: uppercase;
            background: var(--bg-raised);
            color: var(--text-2);
        }

        /* ── Text utils ── */
        .text-green { color: var(--green); }
        .text-red   { color: var(--red); }
        .text-blue  { color: var(--blue); }
        .text-dim   { color: var(--text-2); }
        .text-muted { color: var(--text-3); }
        .text-bold  { font-weight: 600; }
        .truncate   { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

        /* ── Risk bars ── */
        .risk-section { padding: 12px 16px; border-bottom: 1px solid var(--border); }
        .risk-section:last-child { border-bottom: none; }
        .risk-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-size: 12px; }
        .risk-row .label { color: var(--text-2); }
        .risk-row .value { color: var(--text-1); font-weight: 500; font-variant-numeric: tabular-nums; }
        .bar-track { height: 4px; background: var(--bg-raised); border-radius: 2px; overflow: hidden; }
        .bar-fill { height: 100%; border-radius: 2px; transition: width 0.4s ease; }
        .bar-fill.safe    { background: var(--green); }
        .bar-fill.warning { background: var(--amber); }
        .bar-fill.danger  { background: var(--red); }

        .kill-switch-alert {
            margin: 12px 16px;
            padding: 10px 14px;
            background: var(--red-dim);
            border: 1px solid var(--red);
            border-radius: 6px;
            color: var(--red);
            font-size: 12px;
            font-weight: 600;
            text-align: center;
        }

        /* ── Op stats ── */
        .op-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1px;
            background: var(--border);
        }
        .op-cell {
            background: var(--bg-surface);
            padding: 14px;
            text-align: center;
        }
        .op-value { font-size: 18px; font-weight: 700; color: var(--text-1); }
        .op-value.active { color: var(--green); }
        .op-label { font-size: 10px; color: var(--text-3); margin-top: 3px; text-transform: uppercase; letter-spacing: 0.4px; }

        .uptime-row {
            padding: 12px 16px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-top: 1px solid var(--border);
        }
        .uptime-label { font-size: 11px; color: var(--text-3); text-transform: uppercase; letter-spacing: 0.5px; }
        .uptime-value { font-size: 14px; font-weight: 600; color: var(--text-1); font-variant-numeric: tabular-nums; }

        .progress-wrap { padding: 12px 16px; border-top: 1px solid var(--border); }
        .progress-header { display: flex; justify-content: space-between; margin-bottom: 6px; font-size: 11px; color: var(--text-2); }
        .progress-track { height: 3px; background: var(--bg-raised); border-radius: 2px; overflow: hidden; }
        .progress-fill { height: 100%; background: var(--blue); border-radius: 2px; transition: width 0.3s; }
        .progress-detail { font-size: 10px; color: var(--text-3); margin-top: 5px; }

        /* ── Opp feed ── */
        .opp-feed-item {
            padding: 12px 16px;
            border-bottom: 1px solid var(--border);
            display: grid;
            grid-template-columns: 72px 1fr;
            gap: 12px;
            align-items: start;
        }
        .opp-feed-item:last-child { border-bottom: none; }
        .opp-feed-item:hover { background: var(--bg-raised); }

        .opp-left { display: flex; flex-direction: column; gap: 6px; align-items: flex-start; }
        .opp-edge { font-size: 15px; font-weight: 700; color: var(--green); font-variant-numeric: tabular-nums; }
        .opp-right {}
        .opp-title { font-size: 12px; font-weight: 500; color: var(--text-1); margin-bottom: 6px; line-height: 1.4; }
        .opp-platforms { display: flex; flex-direction: column; gap: 4px; }
        .opp-platform-line {
            display: flex; justify-content: space-between; align-items: center;
            padding: 5px 8px;
            background: var(--bg-raised);
            border-radius: 4px;
            font-size: 11px;
        }
        .opp-platform-name { color: var(--text-2); font-weight: 500; }
        .opp-platform-price { font-weight: 600; font-variant-numeric: tabular-nums; }
        .opp-platform-price.buy  { color: var(--green); }
        .opp-platform-price.sell { color: var(--red); }
        .opp-meta { font-size: 10px; color: var(--text-3); margin-top: 5px; }

        /* ── Timing ── */
        .timing-stat-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1px;
            background: var(--border);
        }
        .timing-cell { background: var(--bg-surface); padding: 12px; text-align: center; }
        .timing-value { font-size: 16px; font-weight: 700; font-variant-numeric: tabular-nums; }
        .timing-value.fast   { color: var(--green); }
        .timing-value.medium { color: var(--amber); }
        .timing-value.slow   { color: var(--red); }
        .timing-value.neu    { color: var(--text-1); }
        .timing-label { font-size: 10px; color: var(--text-3); margin-top: 3px; text-transform: uppercase; letter-spacing: 0.4px; }

        .bucket-row {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1px;
            background: var(--border);
            border-top: 1px solid var(--border);
        }
        .bucket-cell { background: var(--bg-surface); padding: 10px; text-align: center; }
        .bucket-count { font-size: 15px; font-weight: 700; }
        .bucket-count.fast   { color: var(--green); }
        .bucket-count.medium { color: var(--blue); }
        .bucket-count.slow   { color: var(--amber); }
        .bucket-count.vslow  { color: var(--red); }
        .bucket-label { font-size: 10px; color: var(--text-3); margin-top: 2px; }

        /* ── Activity dot ── */
        .act-dot {
            width: 6px; height: 6px;
            border-radius: 50%;
            margin-top: 4px;
            flex-shrink: 0;
        }
        .act-dot.fill   { background: var(--green); }
        .act-dot.signal { background: var(--blue); }
        .act-dot.other  { background: var(--text-3); }

        /* ── Empty states ── */
        .empty {
            padding: 32px 16px;
            text-align: center;
            color: var(--text-3);
            font-size: 12px;
        }

        /* ── Connection badge ── */
        .conn-badge {
            position: fixed;
            bottom: 16px;
            right: 16px;
            padding: 5px 10px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 500;
            background: var(--bg-surface);
            border: 1px solid var(--border);
            color: var(--text-2);
        }
        .conn-badge.connected    { border-color: var(--green); color: var(--green); }
        .conn-badge.disconnected { border-color: var(--red);   color: var(--red);   }

        /* ── Scrollbar ── */
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: var(--bg-raised); border-radius: 2px; }
        ::-webkit-scrollbar-thumb:hover { background: var(--border-mid); }


        /* ── Settings drawer ── */
        .settings-btn {
            padding: 4px 12px;
            border-radius: 6px;
            border: 1px solid var(--border-mid);
            background: var(--bg-raised);
            color: var(--text-2);
            font-size: 12px;
            font-weight: 500;
            cursor: pointer;
            font-family: inherit;
        }
        .settings-btn:hover { background: var(--bg-hover); color: var(--text-1); }

        .settings-overlay {
            display: none;
            position: fixed; inset: 0;
            background: rgba(0,0,0,0.5);
            z-index: 200;
        }
        .settings-overlay.open { display: block; }

        .settings-drawer {
            position: fixed;
            top: 0; right: -420px;
            width: 420px; height: 100vh;
            background: var(--bg-surface);
            border-left: 1px solid var(--border-mid);
            z-index: 201;
            display: flex; flex-direction: column;
            transition: right 0.25s ease;
        }
        .settings-drawer.open { right: 0; }

        .settings-header {
            display: flex; align-items: center; justify-content: space-between;
            padding: 16px 20px;
            border-bottom: 1px solid var(--border);
            flex-shrink: 0;
        }
        .settings-title { font-size: 13px; font-weight: 600; color: var(--text-1); }
        .settings-close {
            background: none; border: none; color: var(--text-2);
            font-size: 18px; cursor: pointer; padding: 2px 6px; line-height: 1;
        }
        .settings-close:hover { color: var(--text-1); }

        .settings-body { flex: 1; overflow-y: auto; padding: 0 20px 20px; }

        .settings-section { padding-top: 20px; }
        .settings-section-title {
            font-size: 10px; font-weight: 600; color: var(--text-3);
            text-transform: uppercase; letter-spacing: 0.6px;
            margin-bottom: 12px;
            padding-bottom: 8px;
            border-bottom: 1px solid var(--border);
        }

        .settings-field { margin-bottom: 12px; }
        .settings-label {
            display: block;
            font-size: 11px; font-weight: 500; color: var(--text-2);
            margin-bottom: 5px;
        }
        .settings-label .settings-hint {
            font-weight: 400; color: var(--text-3); margin-left: 4px;
        }
        .settings-input {
            width: 100%;
            padding: 7px 10px;
            background: var(--bg-raised);
            border: 1px solid var(--border);
            border-radius: 6px;
            color: var(--text-1);
            font-size: 12px;
            font-family: inherit;
            outline: none;
        }
        .settings-input:focus { border-color: var(--blue); }
        .settings-input.secret { font-family: monospace; letter-spacing: 0.05em; }

        .settings-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }

        .settings-toggle-row {
            display: flex; align-items: center; justify-content: space-between;
            padding: 9px 0;
            border-bottom: 1px solid var(--border);
        }
        .settings-toggle-row:last-child { border-bottom: none; }
        .toggle-label { font-size: 12px; color: var(--text-1); }
        .toggle-label small { display: block; font-size: 10px; color: var(--text-3); margin-top: 2px; }

        .toggle-switch {
            position: relative; width: 36px; height: 20px; flex-shrink: 0;
        }
        .toggle-switch input { opacity: 0; width: 0; height: 0; }
        .toggle-track {
            position: absolute; inset: 0;
            background: var(--bg-raised); border: 1px solid var(--border-mid);
            border-radius: 10px; cursor: pointer; transition: background 0.2s;
        }
        .toggle-track::after {
            content: ''; position: absolute;
            left: 2px; top: 2px;
            width: 14px; height: 14px;
            background: var(--text-3); border-radius: 50%;
            transition: transform 0.2s, background 0.2s;
        }
        .toggle-switch input:checked + .toggle-track { background: var(--blue-dim); border-color: var(--blue); }
        .toggle-switch input:checked + .toggle-track::after { transform: translateX(16px); background: var(--blue); }

        .settings-footer {
            padding: 16px 20px;
            border-top: 1px solid var(--border);
            display: flex; gap: 8px; flex-shrink: 0;
        }
        .settings-save {
            flex: 1; padding: 9px;
            background: var(--blue); color: #fff;
            border: none; border-radius: 6px;
            font-size: 12px; font-weight: 600; cursor: pointer;
            font-family: inherit;
        }
        .settings-save:hover { opacity: 0.9; }
        .settings-save:disabled { opacity: 0.5; cursor: default; }
        .settings-notice {
            font-size: 10px; color: var(--text-3); text-align: center; margin-top: 8px;
        }
        .settings-msg {
            font-size: 11px; padding: 7px 10px; border-radius: 6px; text-align: center;
            margin-bottom: 8px; display: none;
        }
        .settings-msg.ok  { background: var(--green-dim); color: var(--green); display: block; }
        .settings-msg.err { background: var(--red-dim);   color: var(--red);   display: block; }

        /* ── Cross-platform status card ── */
        .cp-stat-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1px;
            background: var(--border);
        }
        .cp-stat-grid .op-cell { background: var(--bg-surface); }

        .cp-opp-item {
            padding: 12px 16px;
            border-bottom: 1px solid var(--border);
            display: grid;
            grid-template-columns: 72px 1fr;
            gap: 12px;
            align-items: start;
        }
        .cp-opp-item:last-child { border-bottom: none; }
        .cp-opp-item:hover { background: var(--bg-raised); }
        @media (max-width: 1200px) {
            .row-4 { grid-template-columns: 1fr 1fr; }
            .stat-bar { grid-template-columns: repeat(3, 1fr); }
        }
        @media (max-width: 800px) {
            .row-2, .row-3, .row-4 { grid-template-columns: 1fr; }
            .stat-bar { grid-template-columns: repeat(2, 1fr); }
        }
    </style>
</head>
<body>

    <header class="topbar">
        <div class="topbar-left">
            <div class="wordmark">Arb <span>Dashboard</span></div>
            <div class="status-pill">
                <span class="status-dot" id="statusDot"></span>
                <span id="statusText">Connecting</span>
            </div>
        </div>
        <div class="topbar-right">
            <span class="mode-tag dry-run" id="modeBadge">Dry Run</span>
            <button class="settings-btn" id="settingsBtn" onclick="openSettings()">Settings</button>
        </div>
    </header>

    <main class="page">

        <!-- Stat bar -->
        <div class="stat-bar">
            <div class="stat-cell">
                <div class="stat-label">Total P&amp;L</div>
                <div class="stat-value" id="totalPnl">$0.00</div>
            </div>
            <div class="stat-cell">
                <div class="stat-label">Realized P&amp;L</div>
                <div class="stat-value" id="realizedPnl">$0.00</div>
            </div>
            <div class="stat-cell">
                <div class="stat-label">Exposure</div>
                <div class="stat-value neu" id="exposure">$0.00</div>
            </div>
            <div class="stat-cell">
                <div class="stat-label">Open Orders</div>
                <div class="stat-value neu" id="openOrders">0</div>
            </div>
            <div class="stat-cell">
                <div class="stat-label">Opportunities</div>
                <div class="stat-value neu" id="opportunityCount">0</div>
            </div>
            <div class="stat-cell">
                <div class="stat-label">Win Rate</div>
                <div class="stat-value" id="winRate">—</div>
            </div>
        </div>

        <!-- Row 1: Opportunities + Activity -->
        <div class="row row-2">

            <!-- Opportunities -->
            <div class="card">
                <div class="card-head">
                    <span class="card-title">Opportunities</span>
                    <span class="card-meta" id="oppRefresh"></span>
                </div>
                <div class="card-body scroll-body-lg" id="opportunityList">
                    <div class="empty">Scanning markets...</div>
                </div>
            </div>

            <!-- Activity -->
            <div class="card">
                <div class="card-head">
                    <span class="card-title">Activity</span>
                </div>
                <div class="card-body scroll-body-lg" id="activityList">
                    <div class="empty">No activity yet</div>
                </div>
            </div>
        </div>

        <!-- Row 2: Risk + Operational -->
        <div class="row row-2">

            <!-- Risk -->
            <div class="card">
                <div class="card-head">
                    <span class="card-title">Risk</span>
                </div>
                <div class="card-body">
                    <div class="risk-section">
                        <div class="risk-row">
                            <span class="label">Global Exposure</span>
                            <span class="value" id="riskExposure">$0 / $0</span>
                        </div>
                        <div class="bar-track"><div class="bar-fill safe" id="exposureBar" style="width:0%"></div></div>
                    </div>
                    <div class="risk-section">
                        <div class="risk-row">
                            <span class="label">Daily P&amp;L</span>
                            <span class="value" id="riskDailyPnl">$0 / $0</span>
                        </div>
                        <div class="bar-track"><div class="bar-fill safe" id="dailyPnlBar" style="width:0%"></div></div>
                    </div>
                    <div class="risk-section">
                        <div class="risk-row">
                            <span class="label">Drawdown</span>
                            <span class="value" id="riskDrawdown">0% / 0%</span>
                        </div>
                        <div class="bar-track"><div class="bar-fill safe" id="drawdownBar" style="width:0%"></div></div>
                    </div>
                    <div id="killSwitch" style="display:none" class="kill-switch-alert">Kill Switch Active — Trading Halted</div>
                </div>
            </div>

            <!-- Operational -->
            <div class="card">
                <div class="card-head">
                    <span class="card-title">Operational</span>
                    <span class="card-meta" id="streamStatus">Streaming</span>
                </div>
                <div class="card-body">
                    <div class="op-grid">
                        <div class="op-cell">
                            <div class="op-value" id="totalMarkets">0</div>
                            <div class="op-label">Markets</div>
                        </div>
                        <div class="op-cell">
                            <div class="op-value" id="marketsWithData">0</div>
                            <div class="op-label">Order Books</div>
                        </div>
                        <div class="op-cell">
                            <div class="op-value" id="marketsWithPrices">0</div>
                            <div class="op-label">With Prices</div>
                        </div>
                        <div class="op-cell">
                            <div class="op-value active" id="orderbookUpdates">0</div>
                            <div class="op-label">OB Updates</div>
                        </div>
                        <div class="op-cell">
                            <div class="op-value" id="cycleTime">—</div>
                            <div class="op-label">Cycle Time</div>
                        </div>
                        <div class="op-cell">
                            <div class="op-value" id="updatesPerMin">0</div>
                            <div class="op-label">Updates/min</div>
                        </div>
                    </div>
                    <div class="uptime-row">
                        <span class="uptime-label">Uptime</span>
                        <span class="uptime-value" id="uptime">00:00:00</span>
                    </div>
                </div>
            </div>
            </div>
        </div>

        <!-- Row 3: Live feed + Timing + Markets -->
        <div class="row row-3">

            <!-- Live arb feed -->
            <div class="card">
                <div class="card-head">
                    <span class="card-title">Live Arb Feed</span>
                    <span class="card-meta" id="oppCount">0 found</span>
                </div>
                <div class="card-body scroll-body-lg" id="opportunitiesFeed">
                    <div class="empty" id="noOpportunities">Scanning for arbitrage opportunities</div>
                </div>
            </div>

            <!-- Timing -->
            <div class="card">
                <div class="card-head">
                    <span class="card-title">Opportunity Timing</span>
                    <span class="card-meta" id="timingCount">0 tracked</span>
                </div>
                <div class="card-body">
                    <div class="timing-stat-grid">
                        <div class="timing-cell">
                            <div class="timing-value neu" id="avgDuration">—</div>
                            <div class="timing-label">Avg</div>
                        </div>
                        <div class="timing-cell">
                            <div class="timing-value neu" id="minDuration">—</div>
                            <div class="timing-label">Min</div>
                        </div>
                        <div class="timing-cell">
                            <div class="timing-value neu" id="maxDuration">—</div>
                            <div class="timing-label">Max</div>
                        </div>
                        <div class="timing-cell">
                            <div class="timing-value neu" id="activeOpps">0</div>
                            <div class="timing-label">Active</div>
                        </div>
                    </div>
                    <div class="bucket-row">
                        <div class="bucket-cell">
                            <div class="bucket-count fast" id="under100ms">0</div>
                            <div class="bucket-label">&lt;100ms</div>
                        </div>
                        <div class="bucket-cell">
                            <div class="bucket-count medium" id="under500ms">0</div>
                            <div class="bucket-label">&lt;500ms</div>
                        </div>
                        <div class="bucket-cell">
                            <div class="bucket-count slow" id="under1s">0</div>
                            <div class="bucket-label">&lt;1s</div>
                        </div>
                        <div class="bucket-cell">
                            <div class="bucket-count vslow" id="over1s">0</div>
                            <div class="bucket-label">&gt;1s</div>
                        </div>
                    </div>
                    <div class="scroll-body" id="recentTimings">
                        <div class="empty" style="padding:20px">Waiting for data</div>
                    </div>
                </div>
            </div>

            <!-- Markets -->
            <div class="card">
                <div class="card-head">
                    <span class="card-title">Monitored Markets</span>
                </div>
                <div class="card-body scroll-body-lg" id="marketList">
                    <div class="empty">Loading markets</div>
                </div>
            </div>
        </div>

        <!-- Row 4: Cross-Platform (Polymarket x Kalshi) -->
        <div class="row row-2" id="cpRow">

            <!-- Kalshi status + matching progress -->
            <div class="card">
                <div class="card-head">
                    <span class="card-title">Cross-Platform (Kalshi)</span>
                    <span class="card-meta" id="cpStatus">Initializing</span>
                </div>
                <div class="card-body">
                    <div class="cp-stat-grid">
                        <div class="op-cell">
                            <div class="op-value" id="cpKalshiMarkets">0</div>
                            <div class="op-label">Kalshi Mkts</div>
                        </div>
                        <div class="op-cell">
                            <div class="op-value" id="cpPolyMarkets">0</div>
                            <div class="op-label">Poly Mkts</div>
                        </div>
                        <div class="op-cell">
                            <div class="op-value active" id="cpMatchedPairs">0</div>
                            <div class="op-label">Matched Pairs</div>
                        </div>
                        <div class="op-cell">
                            <div class="op-value" id="cpExecComplete">0</div>
                            <div class="op-label">Trades Done</div>
                        </div>
                    </div>
                    <div class="progress-wrap" id="cpProgressWrap">
                        <div class="progress-header">
                            <span>Matching markets</span>
                            <span id="cpProgressPct">0%</span>
                        </div>
                        <div class="progress-track">
                            <div class="progress-fill" id="cpProgressBar" style="width:0%"></div>
                        </div>
                        <div class="progress-detail" id="cpProgressDetail"></div>
                    </div>
                </div>
            </div>

            <!-- Cross-platform opportunities feed -->
            <div class="card">
                <div class="card-head">
                    <span class="card-title">Cross-Platform Opportunities</span>
                    <span class="card-meta" id="cpOppCount">0 found</span>
                </div>
                <div class="card-body scroll-body-lg" id="cpOppFeed">
                    <div class="empty">Waiting for matched pairs</div>
                </div>
            </div>
        </div>


    </main>

    <!-- Settings overlay & drawer -->
    <div class="settings-overlay" id="settingsOverlay" onclick="closeSettings()"></div>
    <div class="settings-drawer" id="settingsDrawer">
        <div class="settings-header">
            <span class="settings-title">Settings</span>
            <button class="settings-close" onclick="closeSettings()">&#x2715;</button>
        </div>
        <div class="settings-body">

            <div class="settings-section">
                <div class="settings-section-title">Mode</div>
                <div class="settings-toggle-row">
                    <div class="toggle-label">
                        Dry Run
                        <small>No real orders placed</small>
                    </div>
                    <label class="toggle-switch">
                        <input type="checkbox" id="cfg-dry-run">
                        <span class="toggle-track"></span>
                    </label>
                </div>
                <div class="settings-toggle-row">
                    <div class="toggle-label">
                        Simulation data
                        <small>Use fake prices instead of live order books</small>
                    </div>
                    <label class="toggle-switch">
                        <input type="checkbox" id="cfg-simulation">
                        <span class="toggle-track"></span>
                    </label>
                </div>
            </div>

            <div class="settings-section">
                <div class="settings-section-title">Budget</div>
                <div class="settings-row">
                    <div class="settings-field">
                        <label class="settings-label">Daily Loss Limit <span class="settings-hint">$</span></label>
                        <input class="settings-input" type="number" id="cfg-max-daily-loss" min="0" step="1">
                    </div>
                    <div class="settings-field">
                        <label class="settings-label">Max Exposure <span class="settings-hint">$</span></label>
                        <input class="settings-input" type="number" id="cfg-max-exposure" min="0" step="10">
                    </div>
                </div>
                <div class="settings-row">
                    <div class="settings-field">
                        <label class="settings-label">Per-Market Limit <span class="settings-hint">$</span></label>
                        <input class="settings-input" type="number" id="cfg-max-position" min="0" step="1">
                    </div>
                    <div class="settings-field">
                        <label class="settings-label">Starting Balance <span class="settings-hint">dry run $</span></label>
                        <input class="settings-input" type="number" id="cfg-initial-balance" min="0" step="100">
                    </div>
                </div>
            </div>

            <div class="settings-section">
                <div class="settings-section-title">Trading</div>
                <div class="settings-row">
                    <div class="settings-field">
                        <label class="settings-label">Min Edge <span class="settings-hint">%</span></label>
                        <input class="settings-input" type="number" id="cfg-min-edge" min="0" max="100" step="0.1">
                    </div>
                    <div class="settings-field">
                        <label class="settings-label">Order Size <span class="settings-hint">default $</span></label>
                        <input class="settings-input" type="number" id="cfg-order-size" min="0" step="1">
                    </div>
                </div>
                <div class="settings-row">
                    <div class="settings-field">
                        <label class="settings-label">Min Order <span class="settings-hint">$</span></label>
                        <input class="settings-input" type="number" id="cfg-min-order" min="0" step="1">
                    </div>
                    <div class="settings-field">
                        <label class="settings-label">Max Order <span class="settings-hint">$</span></label>
                        <input class="settings-input" type="number" id="cfg-max-order" min="0" step="1">
                    </div>
                </div>
                <div class="settings-row">
                    <div class="settings-field">
                        <label class="settings-label">Min Hours to Resolve</label>
                        <input class="settings-input" type="number" id="cfg-min-hours" min="0" step="1">
                    </div>
                    <div class="settings-field">
                        <label class="settings-label">Max Days to Resolve</label>
                        <input class="settings-input" type="number" id="cfg-max-days" min="0" step="1">
                    </div>
                </div>
            </div>

            <div class="settings-section">
                <div class="settings-section-title">API Credentials</div>
                <div class="settings-field">
                    <label class="settings-label">API Key</label>
                    <input class="settings-input secret" type="password" id="cfg-api-key" placeholder="From Polymarket dashboard" autocomplete="off">
                </div>
                <div class="settings-field">
                    <label class="settings-label">API Secret</label>
                    <input class="settings-input secret" type="password" id="cfg-api-secret" autocomplete="off">
                </div>
                <div class="settings-field">
                    <label class="settings-label">Passphrase</label>
                    <input class="settings-input secret" type="password" id="cfg-passphrase" autocomplete="off">
                </div>
                <div class="settings-field">
                    <label class="settings-label">Wallet Private Key <span class="settings-hint">Ethereum/Polygon</span></label>
                    <input class="settings-input secret" type="password" id="cfg-private-key" placeholder="0x..." autocomplete="off">
                </div>
                <div style="font-size:10px; color:var(--text-3); margin-top:4px">
                    Credentials are saved locally to config.yaml only.
                </div>
            </div>


            <div class="settings-section">
                <div class="settings-section-title">Kalshi API Credentials</div>
                <div class="settings-field">
                    <label class="settings-label">Kalshi API Key</label>
                    <input class="settings-input secret" type="password" id="cfg-kalshi-key" placeholder="From Kalshi dashboard > API Keys" autocomplete="off">
                </div>
                <div class="settings-field">
                    <label class="settings-label">Kalshi Private Key <span class="settings-hint">PEM format</span></label>
                    <textarea class="settings-input secret" id="cfg-kalshi-privkey" rows="4" placeholder="-----BEGIN RSA PRIVATE KEY-----&#10;...&#10;-----END RSA PRIVATE KEY-----" autocomplete="off" style="resize:vertical; font-size:10px; font-family:monospace"></textarea>
                </div>
                <div class="settings-toggle-row">
                    <div class="toggle-label">
                        Cross-Platform Arb
                        <small>Scan Polymarket + Kalshi for price differences</small>
                    </div>
                    <label class="toggle-switch">
                        <input type="checkbox" id="cfg-cross-platform">
                        <span class="toggle-track"></span>
                    </label>
                </div>
                <div style="font-size:10px; color:var(--text-3); margin-top:4px">
                    Keys are saved locally to config.yaml only. Never transmitted.
                </div>
            </div>

        </div>
        <div class="settings-footer">
            <div style="flex:1">
                <div class="settings-msg" id="settingsMsg"></div>
                <button class="settings-save" id="settingsSaveBtn" onclick="saveSettings()">Save &amp; Apply</button>
                <div class="settings-notice">Restart the bot for changes to take effect.</div>
            </div>
        </div>
    </div>


    <div class="conn-badge" id="connectionStatus">Connecting</div>
    
    <script>
        let ws = null;
        let state = {};
        let reconnectAttempts = 0;

        function connect() {
            const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            ws = new WebSocket(`${protocol}//${window.location.host}/ws`);

            ws.onopen = () => {
                const badge = document.getElementById('connectionStatus');
                badge.textContent = 'Connected';
                badge.className = 'conn-badge connected';
                reconnectAttempts = 0;
            };

            ws.onclose = () => {
                const badge = document.getElementById('connectionStatus');
                badge.textContent = 'Disconnected';
                badge.className = 'conn-badge disconnected';
                setTimeout(reconnect, Math.min(1000 * Math.pow(2, reconnectAttempts), 30000));
                reconnectAttempts++;
            };

            ws.onerror = (error) => { console.error('WebSocket error:', error); };

            ws.onmessage = (event) => {
                const msg = JSON.parse(event.data);
                if (msg.type === 'initial' || msg.type === 'update') {
                    state = msg.data || msg;
                    updateDashboard();
                } else if (msg.type === 'opportunity') {
                    addOpportunity(msg.data);
                } else if (msg.type === 'activity') {
                    addActivity(msg.data);
                }
            };
        }

        function reconnect() {
            if (ws && ws.readyState === WebSocket.OPEN) return;
            connect();
        }

        function updateDashboard() {
            const statusDot = document.getElementById('statusDot');
            const statusText = document.getElementById('statusText');
            if (state.is_running) {
                statusDot.className = 'status-dot running';
                statusText.textContent = 'Running';
            } else {
                statusDot.className = 'status-dot stopped';
                statusText.textContent = 'Stopped';
            }

            const modeBadge = document.getElementById('modeBadge');
            if (state.mode === 'live') {
                modeBadge.className = 'mode-tag live';
                modeBadge.textContent = 'Live';
            } else {
                modeBadge.className = 'mode-tag dry-run';
                modeBadge.textContent = 'Dry Run';
            }

            updateMetrics();
            updateOpportunities();
            updateActivity();
            updateRisk();
            updateTiming();
            updateOperational();
            updateMarkets();
            updateCrossPlatform();
        }

        function updateMetrics() {
            const portfolio = state.portfolio || {};
            const pnl = portfolio.pnl || {};

            const totalPnl = pnl.total_pnl || 0;
            const realizedPnl = pnl.realized_pnl || 0;
            const exposure = portfolio.total_exposure || 0;
            const winRate = (portfolio.win_rate || 0) * 100;

            const totalEl = document.getElementById('totalPnl');
            totalEl.textContent = formatCurrency(totalPnl);
            totalEl.className = 'stat-value ' + (totalPnl >= 0 ? 'pos' : 'neg');

            const realizedEl = document.getElementById('realizedPnl');
            realizedEl.textContent = formatCurrency(realizedPnl);
            realizedEl.className = 'stat-value ' + (realizedPnl >= 0 ? 'pos' : 'neg');

            document.getElementById('exposure').textContent = formatCurrency(exposure);
            document.getElementById('openOrders').textContent = (state.orders || []).length;
            document.getElementById('opportunityCount').textContent = (state.opportunities || []).length;

            const winEl = document.getElementById('winRate');
            winEl.textContent = winRate > 0 ? `${winRate.toFixed(1)}%` : '\u2014';
            winEl.className = 'stat-value ' + (winRate >= 50 ? 'pos' : winRate > 0 ? 'neu' : '');
        }

        function oppTypeClass(type) {
            if (!type) return 'tag-neutral';
            if (type.includes('bundle') && type.includes('long'))  return 'tag-long';
            if (type.includes('bundle') && type.includes('short')) return 'tag-short';
            if (type.includes('mm'))    return 'tag-mm';
            if (type.includes('cross')) return 'tag-cross';
            return 'tag-neutral';
        }

        function updateOpportunities() {
            const list = document.getElementById('opportunityList');
            const opportunities = state.opportunities || [];

            if (opportunities.length === 0) {
                list.innerHTML = '<div class="empty">Waiting for opportunities</div>';
                return;
            }

            list.innerHTML = opportunities.slice(-20).reverse().map(opp => {
                const typeClass = oppTypeClass(opp.type);
                const typeLabel = (opp.type || 'UNKNOWN').replace(/_/g, ' ').toUpperCase();
                const edgePct = ((opp.edge || 0) * 100).toFixed(2);
                return `<div class="trow opp-row">
                    <span class="tag ${typeClass}">${typeLabel}</span>
                    <span class="truncate text-dim">${opp.market_id || 'Unknown market'}</span>
                    <span class="text-green text-bold">+${edgePct}%</span>
                    <span class="text-muted">${formatTime(opp.timestamp)}</span>
                </div>`;
            }).join('');

            document.getElementById('oppRefresh').textContent = `Updated ${formatTime(state.last_update)}`;
        }

        function updateActivity() {
            const list = document.getElementById('activityList');
            const activities = [
                ...(state.signals || []).map(s => ({...s, activityType: 'signal'})),
                ...(state.trades  || []).map(t => ({...t, activityType: 'trade'}))
            ].sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp)).slice(0, 30);

            if (activities.length === 0) {
                list.innerHTML = '<div class="empty">No activity yet</div>';
                return;
            }

            list.innerHTML = activities.map(act => {
                const isTrade = act.activityType === 'trade';
                const dotClass = isTrade ? 'fill' : 'signal';
                const message = isTrade
                    ? `${act.side} ${(act.size || 0).toFixed(2)} @ ${(act.price || 0).toFixed(4)}`
                    : `${act.action || 'Signal'}: ${act.market_id || ''}`;
                return `<div class="trow activity-row">
                    <span class="act-dot ${dotClass}"></span>
                    <div>
                        <div>${message}</div>
                        <div class="text-muted">${formatTime(act.timestamp)}</div>
                    </div>
                    <span class="text-muted">${isTrade ? 'Trade' : 'Signal'}</span>
                </div>`;
            }).join('');
        }

        function updateRisk() {
            const risk = state.risk || {};

            const exposure = risk.global_exposure || 0;
            const maxExposure = risk.max_global_exposure || 5000;
            const exposurePct = (exposure / maxExposure) * 100;
            document.getElementById('riskExposure').textContent = `$${exposure.toFixed(0)} / $${maxExposure.toLocaleString()}`;
            document.getElementById('exposureBar').style.width = `${Math.min(exposurePct, 100)}%`;
            document.getElementById('exposureBar').className = `bar-fill ${exposurePct < 60 ? 'safe' : exposurePct < 80 ? 'warning' : 'danger'}`;

            const dailyPnl = risk.daily_pnl || 0;
            const maxLoss = risk.max_daily_loss || 500;
            const dailyPnlPct = Math.abs(Math.min(dailyPnl, 0)) / maxLoss * 100;
            document.getElementById('riskDailyPnl').textContent = `$${dailyPnl.toFixed(2)} / -$${maxLoss}`;
            document.getElementById('dailyPnlBar').style.width = `${Math.min(dailyPnlPct, 100)}%`;
            document.getElementById('dailyPnlBar').className = `bar-fill ${dailyPnlPct < 50 ? 'safe' : dailyPnlPct < 80 ? 'warning' : 'danger'}`;

            const drawdown = risk.current_drawdown_pct || 0;
            const maxDrawdown = risk.max_drawdown_pct || 10;
            const drawdownPct = (drawdown / maxDrawdown) * 100;
            document.getElementById('riskDrawdown').textContent = `${drawdown.toFixed(1)}% / ${maxDrawdown}%`;
            document.getElementById('drawdownBar').style.width = `${Math.min(drawdownPct, 100)}%`;
            document.getElementById('drawdownBar').className = `bar-fill ${drawdownPct < 50 ? 'safe' : drawdownPct < 80 ? 'warning' : 'danger'}`;

            document.getElementById('killSwitch').style.display = risk.kill_switch_triggered ? 'block' : 'none';
        }

        function updateTiming() {
            const timing = state.timing || {};
            document.getElementById('timingCount').textContent = `${timing.total_tracked || 0} tracked`;

            const avg = timing.avg_duration_ms;
            if (avg != null) {
                const el = document.getElementById('avgDuration');
                el.textContent = formatDuration(avg);
                el.className = `timing-value ${getDurationClass(avg)}`;
            }
            const min = timing.min_duration_ms;
            if (min != null) {
                const el = document.getElementById('minDuration');
                el.textContent = formatDuration(min);
                el.className = `timing-value ${getDurationClass(min)}`;
            }
            const max = timing.max_duration_ms;
            if (max != null) {
                const el = document.getElementById('maxDuration');
                el.textContent = formatDuration(max);
                el.className = `timing-value ${getDurationClass(max)}`;
            }

            document.getElementById('activeOpps').textContent  = timing.active_opportunities || 0;
            document.getElementById('under100ms').textContent  = timing.under_100ms || 0;
            document.getElementById('under500ms').textContent  = timing.under_500ms || 0;
            document.getElementById('under1s').textContent     = timing.under_1s    || 0;
            document.getElementById('over1s').textContent      = timing.over_1s     || 0;

            const recentList = document.getElementById('recentTimings');
            const recent = timing.recent_durations || [];
            if (recent.length === 0) {
                recentList.innerHTML = '<div class="empty" style="padding:20px">Waiting for data</div>';
                return;
            }
            recentList.innerHTML = recent.slice().reverse().map(item => {
                const typeLabel = (item.type || 'unknown').replace(/_/g, ' ');
                return `<div class="trow timing-row">
                    <span class="text-dim">${typeLabel}</span>
                    <span class="timing-value ${getDurationClass(item.duration_ms)}">${formatDuration(item.duration_ms)}</span>
                    <span class="text-muted">${item.executed ? 'Executed' : ''}</span>
                </div>`;
            }).join('');
        }

        function formatDuration(ms) {
            if (ms == null) return '--';
            if (ms < 1000) return `${Math.round(ms)}ms`;
            return `${(ms / 1000).toFixed(1)}s`;
        }

        function getDurationClass(ms) {
            if (ms < 200)  return 'fast';
            if (ms < 1000) return 'medium';
            return 'slow';
        }

        let lastUpdateCount = 0;
        let lastUpdateTime = Date.now();

        function updateOperational() {
            const op = state.operational || {};


document.getElementById('totalMarkets').textContent = op.total_markets || 0;

            document.getElementById('marketsWithData').textContent  = op.markets_with_orderbooks || 0;
            document.getElementById('marketsWithPrices').textContent = op.markets_with_prices   || 0;
            document.getElementById('orderbookUpdates').textContent  = formatNumber(op.orderbook_updates || 0);

            const now = Date.now();
            const timeDiff = (now - lastUpdateTime) / 1000;
            const updateDiff = (op.orderbook_updates || 0) - lastUpdateCount;
            if (timeDiff > 0 && lastUpdateCount > 0) {
                document.getElementById('updatesPerMin').textContent = Math.round((updateDiff / timeDiff) * 60);
            }
            lastUpdateCount = op.orderbook_updates || 0;
            lastUpdateTime = now;

            const updatesPerSec = (op.orderbook_updates || 0) / Math.max(state.uptime_seconds || 1, 1);
            if (updatesPerSec > 0) {
                document.getElementById('cycleTime').textContent = formatCycleTime((op.total_markets || 1) / updatesPerSec);
            }

            const statusEl = document.getElementById('streamStatus');
            if (op.is_streaming) {
                statusEl.textContent = 'Streaming';
                statusEl.style.color = 'var(--green)';
            } else {
                statusEl.textContent = 'Stopped';
                statusEl.style.color = 'var(--red)';
            }

            if (state.uptime_seconds) {
                document.getElementById('uptime').textContent = formatUptime(state.uptime_seconds);
            }
        }

        function formatNumber(num) {
            if (num >= 1000000) return (num / 1000000).toFixed(1) + 'M';
            if (num >= 1000)    return (num / 1000).toFixed(1) + 'K';
            return num.toString();
        }

        function formatCycleTime(seconds) {
            if (seconds < 60)   return Math.round(seconds) + 's';
            if (seconds < 3600) return Math.round(seconds / 60) + 'm';
            return (seconds / 3600).toFixed(1) + 'h';
        }

        function formatUptime(seconds) {
            const h = Math.floor(seconds / 3600);
            const m = Math.floor((seconds % 3600) / 60);
            const s = Math.floor(seconds % 60);
            return `${String(h).padStart(2,'0')}:${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}`;
        }


        function updateOpportunitiesFeed() {
            const feed     = document.getElementById('opportunitiesFeed');
            const noOpps   = document.getElementById('noOpportunities');
            const oppCount = document.getElementById('oppCount');

            const allOpportunities = (state.opportunities || []).map(opp => ({
                title: opp.market_question || 'Bundle Arbitrage',
                category: detectCategory(opp.market_question || ''),
                edge: opp.net_edge_pct || opp.edge_pct || 0,
                platform1: { name: 'Polymarket', price: opp.yes_price || 0.5 },
                platform2: { name: 'Polymarket', price: opp.no_price  || 0.5 },
                info: 'Bundle: YES + NO < 100%'
            })).sort((a, b) => (b.edge || 0) - (a.edge || 0));

            const arbCount = allOpportunities.filter(o => o.edge > 0).length;
            oppCount.textContent = arbCount > 0 ? `${arbCount} arb found` : '0 found';

            if (allOpportunities.length === 0) {
                noOpps.style.display = 'block';
                feed.innerHTML = '';
                return;
            }
            noOpps.style.display = 'none';

            feed.innerHTML = allOpportunities.slice(0, 15).map(opp => {
                const hasArb  = opp.edge > 0;
                const edgePct = (opp.edge * 100).toFixed(2);
                return `<div class="opp-feed-item">
                    <div class="opp-left">
                        <div class="opp-edge">${hasArb ? '+' + edgePct + '%' : '\u2014'}</div>
                        <span class="tag tag-long">BUNDLE</span>
                        <span class="cat-tag">${opp.category}</span>
                    </div>
                    <div class="opp-right">
                        <div class="opp-title">${truncate(opp.title, 70)}</div>
                        <div class="opp-platforms">
                            <div class="opp-platform-line">
                                <span class="opp-platform-name">YES</span>
                                <span class="opp-platform-price ${hasArb ? 'buy' : ''}">${formatPct(opp.platform1.price)}</span>
                            </div>
                            <div class="opp-platform-line">
                                <span class="opp-platform-name">NO</span>
                                <span class="opp-platform-price ${hasArb ? 'buy' : ''}">${formatPct(opp.platform2.price)}</span>
                            </div>
                        </div>
                        <div class="opp-meta">${opp.info}</div>
                    </div>
                </div>`;
            }).join('');
        }

        function detectCategory(text) {
            const t = text.toLowerCase();
            if (t.includes('nfl') || t.includes('football')) return 'NFL';
            if (t.includes('nba') || t.includes('basketball')) return 'NBA';
            if (t.includes('trump') || t.includes('biden') || t.includes('election') || t.includes('president')) return 'Politics';
            if (t.includes('bitcoin') || t.includes('btc') || t.includes('ethereum') || t.includes('crypto')) return 'Crypto';
            if (t.includes('fed') || t.includes('rate') || t.includes('inflation')) return 'Finance';
            return 'Other';
        }

        function formatPct(val) {
            if (val == null) return '--';
            return (val * 100).toFixed(0) + '%';
        }

        function truncate(str, len) {
            if (!str) return '';
            return str.length > len ? str.substring(0, len) + '...' : str;
        }

        function updateMarkets() {
            const list      = document.getElementById('marketList');
            const markets   = state.markets || {};
            const marketIds = Object.keys(markets);
            if (marketIds.length === 0) {
                list.innerHTML = '<div class="empty">Loading markets</div>';
                return;
            }

            list.innerHTML = marketIds.slice(0, 20).map(id => {
                const m      = markets[id];
                const bid    = m.best_bid_yes || 0;
                const ask    = m.best_ask_yes || 0;
                const spread = ask - bid;
                const category = detectCategory(m.question || id);
                return `<div class="trow market-row">
                    <span class="truncate text-dim">${truncate(m.question || id, 50)}</span>
                    <span class="text-dim">${bid.toFixed(2)} / ${ask.toFixed(2)}</span>
                    <span class="text-muted">${(spread * 100).toFixed(1)}c</span>
                    <span class="cat-tag">${category}</span>
                </div>`;
            }).join('');
        }


        function updateCrossPlatform() {
            const cp = state.cross_platform || {};

            document.getElementById('cpKalshiMarkets').textContent = formatNumber(cp.kalshi_markets || 0);
            document.getElementById('cpPolyMarkets').textContent   = formatNumber(cp.polymarket_markets || 0);
            document.getElementById('cpMatchedPairs').textContent  = cp.matched_pairs || 0;

            // Executor stats (complete legs)
            const exec = state.stats || {};
            document.getElementById('cpExecComplete').textContent = exec.cp_complete || 0;

            // Matching progress
            const status = cp.matching_status || 'idle';
            const statusEl = document.getElementById('cpStatus');
            const pct = cp.matching_progress || 0;
            document.getElementById('cpProgressPct').textContent = pct + '%';
            document.getElementById('cpProgressBar').style.width = pct + '%';

            if (status === 'complete') {
                statusEl.textContent = 'Active';
                statusEl.style.color = 'var(--green)';
                document.getElementById('cpProgressWrap').style.display = 'none';
            } else if (status === 'matching') {
                statusEl.textContent = 'Matching…';
                statusEl.style.color = 'var(--amber)';
                document.getElementById('cpProgressWrap').style.display = 'block';
            } else if (status === 'loading') {
                statusEl.textContent = 'Loading markets…';
                statusEl.style.color = 'var(--text-2)';
                document.getElementById('cpProgressWrap').style.display = 'none';
            } else {
                statusEl.textContent = cp.enabled ? 'Starting…' : 'Disabled';
                statusEl.style.color = '';
                document.getElementById('cpProgressWrap').style.display = 'none';
            }

            if (cp.matching_checked && cp.matching_total) {
                document.getElementById('cpProgressDetail').textContent =
                    formatNumber(cp.matching_checked) + ' / ' + formatNumber(cp.matching_total) + ' comparisons';
            }

            // Opportunities feed
            const feed     = document.getElementById('cpOppFeed');
            const oppCount = document.getElementById('cpOppCount');
            const opps     = cp.opportunities || [];
            oppCount.textContent = opps.length > 0 ? opps.length + ' found' : '0 found';

            if (opps.length === 0) {
                const matched = cp.matched_pairs || 0;
                feed.innerHTML = '<div class="empty">' +
                    (matched > 0 ? 'Scanning ' + matched + ' pairs for edge…' : 'Waiting for matched pairs') +
                    '</div>';
                return;
            }

            feed.innerHTML = opps.map(function(opp) {
                const edgePct    = ((opp.edge_pct || 0) * 100).toFixed(2);
                const compToken  = (opp.token === 'YES') ? 'NO' : 'YES';
                const compPrice  = 1 - (opp.sell_price || 0.5);
                return '<div class="cp-opp-item">' +
                    '<div class="opp-left">' +
                        '<div class="opp-edge">+' + edgePct + '%</div>' +
                        '<span class="tag tag-cross">CROSS</span>' +
                    '</div>' +
                    '<div class="opp-right">' +
                        '<div class="opp-title">' + truncate(opp.market || 'Unknown', 70) + '</div>' +
                        '<div class="opp-platforms">' +
                            '<div class="opp-platform-line">' +
                                '<span class="opp-platform-name">Buy ' + opp.token + ' • ' + (opp.buy_platform || '') + '</span>' +
                                '<span class="opp-platform-price buy">' + formatPct(opp.buy_price) + '</span>' +
                            '</div>' +
                            '<div class="opp-platform-line">' +
                                '<span class="opp-platform-name">Buy ' + compToken + ' • ' + (opp.sell_platform || '') + '</span>' +
                                '<span class="opp-platform-price sell">' + formatPct(compPrice) + '</span>' +
                            '</div>' +
                        '</div>' +
                        '<div class="opp-meta">Size: $' + (opp.suggested_size || 0).toFixed(0) + ' · Net edge: +' + edgePct + '%</div>' +
                    '</div>' +
                '</div>';
            }).join('');
        }

        function formatCurrency(value) {
            const sign = value >= 0 ? '' : '-';
            return `${sign}$${Math.abs(value).toFixed(2)}`;
        }

        function formatTime(timestamp) {
            if (!timestamp) return '';
            return new Date(timestamp).toLocaleTimeString();
        }

        function addOpportunity(opp) {
            if (!state.opportunities) state.opportunities = [];
            state.opportunities.push(opp);
            updateOpportunities();
        }

        function addActivity(activity) {
            if (!state.signals) state.signals = [];
            state.signals.push(activity);
            updateActivity();
        }


        // ── Settings drawer ──────────────────────────────────────────────

        function openSettings() {
            document.getElementById('settingsOverlay').classList.add('open');
            document.getElementById('settingsDrawer').classList.add('open');
            loadSettings();
        }

        function closeSettings() {
            document.getElementById('settingsOverlay').classList.remove('open');
            document.getElementById('settingsDrawer').classList.remove('open');
        }

        async function loadSettings() {
            try {
                const cfg = await fetch('/api/config').then(r => r.json());
                const t = cfg.trading || {};
                const r = cfg.risk    || {};
                const m = cfg.mode    || {};
                const a = cfg.api     || {};

                setChecked('cfg-dry-run',        m.trading_mode !== 'live');
                setChecked('cfg-simulation',      m.data_mode    === 'simulation');
                setVal('cfg-max-daily-loss',  r.max_daily_loss);
                setVal('cfg-max-exposure',    r.max_global_exposure);
                setVal('cfg-max-position',    r.max_position_per_market);
                setVal('cfg-initial-balance', m.dry_run_initial_balance);

                setVal('cfg-min-edge',   (t.min_edge  || 0) * 100);
                setVal('cfg-order-size', t.default_order_size);
                setVal('cfg-min-order',  t.min_order_size);
                setVal('cfg-max-order',  t.max_order_size);
                setVal('cfg-min-hours',  t.min_hours_to_resolve);
                setVal('cfg-max-days',   t.max_days_to_resolve);

                setChecked('cfg-cross-platform', m.cross_platform_enabled);

                // Show placeholder for credentials, never expose stored values
                if (a.kalshi_api_key && !a.kalshi_api_key.startsWith('YOUR')) {
                    document.getElementById('cfg-kalshi-key').placeholder = '(saved)';
                }
                if (a.kalshi_private_key && !a.kalshi_private_key.includes('YOUR_KALSHI')) {
                    document.getElementById('cfg-kalshi-privkey').placeholder = '(saved)';
                }
                if (a.api_key && a.api_key !== 'YOUR_POLYMARKET_API_KEY_HERE') {
                    document.getElementById('cfg-api-key').placeholder = '(saved)';
                }
                if (a.private_key && a.private_key !== 'YOUR_PRIVATE_KEY_HERE') {
                    document.getElementById('cfg-private-key').placeholder = '(saved)';
                }
            } catch (e) {
                console.error('Failed to load settings:', e);
            }
        }

        function setVal(id, val) {
            const el = document.getElementById(id);
            if (el && val != null) el.value = val;
        }

        function setChecked(id, val) {
            const el = document.getElementById(id);
            if (el) el.checked = !!val;
        }

        async function saveSettings() {
            const btn = document.getElementById('settingsSaveBtn');
            const msg = document.getElementById('settingsMsg');
            btn.disabled = true;
            msg.className = 'settings-msg';

            const minEdge = parseFloat(document.getElementById('cfg-min-edge').value || '0') / 100;
            const isDryRun = document.getElementById('cfg-dry-run').checked;

            const updates = {
                mode: {
                    trading_mode:          isDryRun ? 'dry_run' : 'live',
                    data_mode:             document.getElementById('cfg-simulation').checked ? 'simulation' : 'real',
                    dry_run_initial_balance: parseFloat(document.getElementById('cfg-initial-balance').value || '0'),
                },
                risk: {
                    max_daily_loss:         parseFloat(document.getElementById('cfg-max-daily-loss').value || '0'),
                    max_global_exposure:    parseFloat(document.getElementById('cfg-max-exposure').value || '0'),
                    max_position_per_market: parseFloat(document.getElementById('cfg-max-position').value || '0'),
                },
                trading: {
                    min_edge:             minEdge,
                    default_order_size:   parseFloat(document.getElementById('cfg-order-size').value || '0'),
                    min_order_size:       parseFloat(document.getElementById('cfg-min-order').value || '0'),
                    max_order_size:       parseFloat(document.getElementById('cfg-max-order').value || '0'),
                    min_hours_to_resolve: parseInt(document.getElementById('cfg-min-hours').value || '0'),
                    max_days_to_resolve:  parseInt(document.getElementById('cfg-max-days').value || '0'),
                },
            };

            // Only include credentials if the user typed something
            const apiKey    = document.getElementById('cfg-api-key').value.trim();
            const apiSecret = document.getElementById('cfg-api-secret').value.trim();
            const passphrase = document.getElementById('cfg-passphrase').value.trim();
            const privateKey = document.getElementById('cfg-private-key').value.trim();

            const kalshiKey     = document.getElementById('cfg-kalshi-key').value.trim();
            const kalshiPrivKey = document.getElementById('cfg-kalshi-privkey').value.trim();
            const crossPlatform = document.getElementById('cfg-cross-platform').checked;

            if (apiKey || apiSecret || passphrase || privateKey || kalshiKey || kalshiPrivKey) {
                updates.api = {};
                if (apiKey)        updates.api.api_key          = apiKey;
                if (apiSecret)     updates.api.api_secret        = apiSecret;
                if (passphrase)    updates.api.passphrase        = passphrase;
                if (privateKey)    updates.api.private_key       = privateKey;
                if (kalshiKey)     updates.api.kalshi_api_key    = kalshiKey;
                if (kalshiPrivKey) updates.api.kalshi_private_key = kalshiPrivKey;
            }

            updates.mode = updates.mode || {};
            updates.mode.cross_platform_enabled = crossPlatform;
            updates.mode.kalshi_enabled         = crossPlatform;

            try {
                const res = await fetch('/api/settings', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(updates),
                });
                const data = await res.json();
                if (data.success) {
                    msg.textContent = 'Saved. Restart the bot to apply.';
                    msg.className = 'settings-msg ok';
                    // Clear credential fields after save
                    ['cfg-api-key','cfg-api-secret','cfg-passphrase','cfg-private-key','cfg-kalshi-key','cfg-kalshi-privkey'].forEach(id => {
                        document.getElementById(id).value = '';
                    });
                } else {
                    msg.textContent = 'Error: ' + (data.error || 'Unknown error');
                    msg.className = 'settings-msg err';
                }
            } catch (e) {
                msg.textContent = 'Failed to save: ' + e.message;
                msg.className = 'settings-msg err';
            }
            btn.disabled = false;
        }

        setInterval(() => {
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({type: 'ping'}));
            }
        }, 25000);

        async function fetchState() {
            try {
                const response = await fetch('/api/state');
                state = await response.json();
                updateDashboard();
            } catch (e) {
                console.error('Failed to fetch state:', e);
            }
        }

        connect();
        fetchState();
        setInterval(fetchState, 5000);
    </script>
</body>
</html>'''


# Create the app
app = create_app()

