"""Navigation contract: delayed initial render, one visible section list, section reported open (no positional .last)."""
import inspect
import pytest
import validation.browser_e2e_polytomous_dif as B
import validation.browser_e2e_ribbon_routes as R

PAGE = """<html><body><div data-testid="stApp" data-test-connection-state="CONNECTING" data-test-script-state="initial"></div>
<div class="st-key-ep_nav" style="display:none"><details><summary><p>Menu</p></summary><button>Stale</button></details></div><script>
setTimeout(() => { const app = document.querySelector('[data-testid=stApp]');
  app.setAttribute('data-test-connection-state', 'CONNECTED'); app.setAttribute('data-test-script-state', 'notRunning');   // delayed initial render
  const nav = document.createElement('div'); nav.className = 'st-key-ep_nav';
  nav.innerHTML = '<button><p>Direct</p></button><details><summary><p>Menu</p></summary><div id="body"></div></details>';
  document.body.appendChild(nav);
  nav.querySelector('details').addEventListener('toggle', () => setTimeout(() => {      // content arrives after the click
      document.getElementById('body').innerHTML = '<button>Route A</button><button>Route B</button>'; }, 700));
}, 900);
</script></body></html>"""


def test_shared_helper_used_by_nav_and_menu_routes_without_positional_last():
    for fn in (B._nav, R.menu_routes):
        src = inspect.getsource(fn)
        assert "open_menu(page, menu)" in src and ".last" not in src and "wait_for_timeout(200)" not in src
    src = inspect.getsource(B.open_menu)
    assert "wait_ready(page" in src and '"open", ""' in src and ":visible" in src and "to_have_count(1" in src and "force" not in src
    src = inspect.getsource(B.nav_panel)
    assert 'aria-expanded", "true"' in src and ":visible" in src and "to_have_count(1" in src and "force" not in src


def test_open_menu_waits_for_render_and_ignores_hidden_popovers():
    sync = pytest.importorskip("playwright.sync_api")
    with sync.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:  # pragma: no cover - browser binary not installed
            pytest.skip(f"chromium unavailable: {exc}")
        page = browser.new_page(); page.set_content(PAGE)
        button, body = B.open_menu(page, "Menu", timeout=5_000, render_timeout=5_000)
        assert body.get_by_role("button").all_inner_texts() == ["Route A", "Route B"]   # never the hidden stale list
        direct, none = B.open_menu(page, "Direct", timeout=5_000, render_timeout=5_000)
        assert none is None and direct.inner_text().strip() == "Direct"
        B.close_menu(page, button, timeout=5_000)
        browser.close()


def test_ribbon_popovers_do_not_rerun_on_open_and_close_via_generation_key():
    import re
    from pathlib import Path
    src = Path(B.ROOT / "app.py").read_text(encoding="utf-8")
    popovers = re.findall(r"st\.popover\(([^\n]*)\)", src)
    assert len(popovers) == 2 and all("_ribbon_key(" in c and "on_change" not in c for c in popovers)
    sections = re.findall(r"st\.expander\((_design\.tx\(menu\)[^\n]*)\)", src)
    assert len(sections) == 1 and "_ribbon_key(menu)" in sections[0] and "on_change" not in sections[0]
    assert '"_ribbon_generation"] = st.session_state.get("_ribbon_generation", 0) + 1' in src   # navigate_to closes the phone menu
