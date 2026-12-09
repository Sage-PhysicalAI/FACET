"""Write isolated fake VLM credentials; never read developer credentials."""


def configure_vlm(
    tmp_path, monkeypatch, key="test-secret", host="https://vlm.example.com"
):
    path = tmp_path / "test.petreloss.conf"
    path.write_text(f"[vlm]\ndeep_infer_api_key = {key}\ndeep_infer_host = {host}\n")
    monkeypatch.setenv("PETRELOSS_CONF", str(path))
    return path
