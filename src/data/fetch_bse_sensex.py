from src.data.fetch_official_snapshot import save_official_snapshot


if __name__ == "__main__":
    snapshot = save_official_snapshot("SENSEX")
    print(snapshot.to_string(index=False))
