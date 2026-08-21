import logging

from research.data.downloader import fetch_agg_trades

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    )
    fetch_agg_trades()
