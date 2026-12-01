"""Ribbon navigation contract: delayed initial render, aria-expanded, single visible popover (no positional .last)."""
import inspect
import pytest
import validation.browser_e2e_polytomous_dif as B
import validation.browser_e2e_ribbon_routes as R

PAGE = """<html><body><div data-testid="stApp" data-test-connection-state="CONNECTING" data-test-script-state="initial"></div><script>
setTimeout(() => { const app = document.querySelector('[data-testid=stApp]');
  app.setAttribute('data-test-connection-state', 'CONNECTED'); app.setAttribute('data-test-script-state', 'notRunning');   // delayed initial render (ribbon appears late)
  const b = document.createElement('button'); b.textContent = 'Menu'; b.setAttribute('aria-expanded', 'false');
  b.setAttribute('aria-haspopup', 'dialog'); document.body.appendChild(b);
  const stale = document.createElement('div'); stale.dataset.testid = 'stPopoverBody'; stale.style.display = 'none';
  stale.innerHTML = '<button>Stale</button>'; document.body.appendChild(stale);   // hidden popover left in the DOM
  b.onclick = () => { if (b.getAttribute('aria-expanded') === 'true') { b.setAttribute('aria-expanded', 'false');
      const p = document.getElementById('live'); if (p) p.remove(); return; }
    b.setAttribute('aria-expanded', 'true');
    setTimeout(() => { const p = document.createElement('div'); p.dataset.testid = 'stPopoverBody'; p.id = 'live';
      p.innerHTML = '<button>Route A</button><button>Route B</button>'; document.body.appendChild(p); }, 700); };
}, 900);
</script></body></html>"""


def test_shared_helper_used_by_nav_and_menu_routes_without_positional_last():
    for fn in (B._nav, R.menu_routes):
        src = inspect.getsource(fn)
        assert "open_menu(page, menu)" in src and ".last" not in src and "wait_for_timeout(200)" not in src
    src = inspect.getsource(B.open_menu)
    assert "wait_ready(page" in src and 'aria-expanded", "true"' in src and ":visible" in src and "to_have_count(1" in src and "force" not in src


def test_open_menu_waits_for_render_and_ignores_hidden_popovers():
    sync = pytest.importorskip("playwright.sync_api")
    with sync.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:  # pragma: no cover - browser binary not installed
            pytest.skip(f"chromium unavailable: {exc}")
        page = browser.new_page(); page.set_content(PAGE)
        button, body = B.open_menu(page, "Menu", timeout=5_000, render_timeout=5_000)
        assert body.get_by_role("button").all_inner_texts() == ["Route A", "Route B"]   # never the hidden stale body
        B.close_menu(page, button, timeout=5_000)
        browser.close()


def test_ribbon_popovers_do_not_rerun_on_open_and_close_via_generation_key():
    import ast, re
    from pathlib import Path
    src = Path(B.ROOT / "app.py").read_text(encoding="utf-8")
    calls = re.findall(r"st\.popover\(([^\n]*)\)", src)
    assert len(calls) == 2 and all("_ribbon_key(" in c and "on_change" not in c for c in calls)
    assert '"_ribbon_generation"] = st.session_state.get("_ribbon_generation", 0) + 1' in src   # navigate_to closes menus
