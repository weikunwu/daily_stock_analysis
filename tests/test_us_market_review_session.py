"""Regression tests for the regular-session boundary in US market reports."""

from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from data_provider.yfinance_fetcher import YfinanceFetcher
from src.core.market_review import run_market_review
from src.core.trading_calendar import build_market_phase_context
from src.market_analyzer import MarketAnalyzer
from src.services.daily_market_context import DailyMarketContextService


def _clock(at: str):
    return build_market_phase_context(
        market="us", current_time=datetime.fromisoformat(at).replace(tzinfo=timezone.utc),
    )


@pytest.mark.parametrize(
    ("when", "phase", "last_close"),
    [
        ("2026-12-07T08:34:00", "premarket", "2026-12-04"),
        ("2026-12-07T15:00:00", "intraday", "2026-12-04"),
        ("2026-12-05T08:01:00", "non_trading", "2026-12-04"),
    ],
)
def test_non_closed_session_never_generates_close_analysis(when, phase, last_close):
    config = SimpleNamespace(report_language="en")
    with patch("src.market_analyzer.DataFetcherManager") as manager, patch(
        "src.market_analyzer.build_market_phase_context", return_value=_clock(when),
    ):
        market = MarketAnalyzer(region="us", config=config)
        market.generate_market_review = Mock()
        result = market.run_daily_review_with_snapshot()
    assert result.structured_payload["market_phase"] == phase
    assert result.structured_payload["session_data_verified"] is False
    assert f"Latest completed regular session: {last_close}" in result.report
    assert result.market_light_snapshot is None
    assert not result.overview.indices
    market.generate_market_review.assert_not_called()
    manager.return_value.get_main_indices.assert_not_called()


def test_premarket_notifier_gets_status_instead_of_close_recap():
    notifier = Mock()
    with patch("src.market_analyzer.DataFetcherManager"), patch(
        "src.market_analyzer.build_market_phase_context", return_value=_clock("2026-12-07T08:34:00"),
    ), patch("src.core.market_review._record_market_review_notification_run"):
        result = run_market_review(
            notifier=notifier, config=SimpleNamespace(report_language="zh", market_review_region="us"),
            save_report_file=False, persist_history=False, return_structured=True,
        )
    assert result.market_review_payload["market_phase"] == "premarket"
    assert "2026-12-07 美股盘前" in notifier.send.call_args.args[0]
    assert "最近完成的常规交易日：2026-12-04" in notifier.send.call_args.args[0]
    assert "股指全线收低" not in notifier.send.call_args.args[0]


def _index(code, session_date=None):
    return {
        "code": code, "name": code, "session_date": session_date,
        "current": 100, "change": 1, "change_pct": 1, "open": 99, "high": 101,
        "low": 98, "prev_close": 99, "volume": 10, "amount": 0, "amplitude": 3,
    }


def test_postclose_uses_new_york_trading_date_across_utc_midnight():
    with patch("src.market_analyzer.DataFetcherManager") as manager, patch(
        "src.market_analyzer.build_market_phase_context", return_value=_clock("2026-12-08T00:20:00"),
    ):
        data = manager.return_value
        data.get_main_indices.return_value = [
            _index("SPX", "2026-12-07"), _index("IXIC", "2026-12-04"), _index("DJI"),
        ]
        data.get_market_stats.return_value = {"up_count": 100}
        data.get_sector_rankings.return_value = (
            [
                {"name": "Technology", "ticker": "XLK", "change_pct": 2, "session_date": "2026-12-07"},
                {"name": "Energy", "ticker": "XLE", "change_pct": 1, "session_date": "2026-12-04"},
            ],
            [],
        )
        market = MarketAnalyzer(region="us", config=SimpleNamespace(report_language="en"))
        market.search_market_news = Mock(return_value=[])
        market._merge_persisted_market_intelligence = Mock(side_effect=lambda news: news)
        market.generate_market_review = Mock(return_value="## Wrong model title\n\n### 1. Market Summary\nDated summary.")
        result = market.run_daily_review_with_snapshot()

    assert result.report.startswith("## 2026-12-07 US regular-session close (ET)")
    assert "Wrong model title" not in result.report
    assert result.structured_payload["market_phase"] == "postmarket"
    assert result.structured_payload["session_data_verified"] is True
    assert [index.code for index in result.overview.indices] == ["SPX"]
    assert [sector["ticker"] for sector in result.overview.top_sectors] == ["XLK"]
    assert "breadth" not in result.structured_payload


def test_postclose_without_dated_index_data_does_not_call_model():
    with patch("src.market_analyzer.DataFetcherManager") as manager, patch(
        "src.market_analyzer.build_market_phase_context", return_value=_clock("2026-12-08T00:20:00"),
    ):
        data = manager.return_value
        data.get_main_indices.return_value = [_index("SPX", "2026-12-04")]
        data.get_market_stats.return_value = {}
        data.get_sector_rankings.return_value = ([], [])
        market = MarketAnalyzer(region="us", config=SimpleNamespace(report_language="en"))
        market.generate_market_review = Mock()
        result = market.run_daily_review_with_snapshot()

    assert "No verified closing data" in result.report
    assert result.structured_payload["session_data_verified"] is False
    market.generate_market_review.assert_not_called()


@pytest.mark.parametrize(
    ("phase", "verified", "as_of", "accepted"),
    [
        ("postmarket", True, "2026-12-04", True),
        ("postmarket", True, "2026-12-07", False),
        ("premarket", True, "2026-12-04", False),
        ("postmarket", False, "2026-12-04", False),
        (None, None, "2026-12-04", False),
    ],
)
def test_stock_context_requires_tagged_and_matching_us_close(phase, verified, as_of, accepted):
    context = DailyMarketContextService(db_manager=Mock())._build_context_from_payload(
        region="us", trade_date=date(2026, 12, 4), source="analysis_history", query_id="same-query",
        payload={
            "markets": {
                "us": {
                    "summary": "US snapshot", "date": as_of, "market_phase": phase,
                    "session_data_verified": verified,
                },
            },
        },
    )
    assert (context is not None) is accepted


def test_yahoo_index_quote_exposes_source_session_not_runtime_date():
    hist = pd.DataFrame(
        {"Open": [99, 100], "High": [102, 104], "Low": [98, 99], "Close": [100, 103], "Volume": [10, 11]},
        index=pd.DatetimeIndex(["2026-12-03", "2026-12-04"], tz="America/New_York"),
    )
    yf = Mock()
    yf.Ticker.return_value.history.return_value = hist
    index = YfinanceFetcher()._fetch_yf_ticker_data(yf, "^GSPC", "S&P 500", "SPX")
    assert index["session_date"] == "2026-12-04"
    assert index["change"] == 3
