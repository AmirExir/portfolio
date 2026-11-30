"""Equity groups shared by the dashboard, report generator and policy features."""

AI_INFRASTRUCTURE_EQUITIES: dict[str, str] = {
    "NBIS": "Nebius Group",
    "CRWV": "CoreWeave",
    "IREN": "IREN Limited",
}

DEFAULT_EQUITY_SYMBOLS: tuple[str, ...] = (
    "AAPL", "MSFT", "NVDA", "AMD", "INTC", "GOOGL", "AMZN", "META", "TSLA", "RIOT", "AVGO", "GEV",
    "MU", "WDC", "STX", "SNDK", "SPCX", *AI_INFRASTRUCTURE_EQUITIES,
    "ORCL", "NFLX", "JPM", "BAC", "WFC", "C", "GS", "MS", "V",
    "UNH", "LLY", "JNJ", "WMT", "PG", "KO", "HD", "PEP", "DELL",
    "DAL", "UAL", "AAL", "LUV", "XOM", "CVX", "COP", "OXY", "SLB", "EOG",
)
