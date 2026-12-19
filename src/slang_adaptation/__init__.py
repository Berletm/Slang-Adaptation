"""Local analysis of English–Russian parallel data."""


def main():
    from .config import Settings
    from .data.pipeline import analyze, prepare

    cfg = Settings()
    print(prepare(analyze(cfg), cfg)[1])
