/**
 * RetinaCare AI - Theme Manager
 * Apple-style Dark / Light Mode with system preference detection and persistence.
 */

const THEME_STORAGE_KEY = "retinacare-ui-theme";

class ThemeManager {
    constructor() {
        this.currentTheme = "dark";
        this.init();
    }

    init() {
        if (this.initialized) {
            this.updateToggleIcon();
            return;
        }
        this.initialized = true;

        // Read saved preference or system preference
        const saved = localStorage.getItem(THEME_STORAGE_KEY);
        if (saved && (saved === "dark" || saved === "light")) {
            this.setTheme(saved);
        } else {
            const systemPrefersLight = window.matchMedia("(prefers-color-scheme: light)").matches;
            this.setTheme(systemPrefersLight ? "light" : "dark");
        }

        // Listen for OS system theme changes
        window.matchMedia("(prefers-color-scheme: light)").addEventListener("change", (e) => {
            if (!localStorage.getItem(THEME_STORAGE_KEY)) {
                this.setTheme(e.matches ? "light" : "dark");
            }
        });
    }

    setTheme(theme) {
        this.currentTheme = theme;
        document.documentElement.setAttribute("data-theme", theme);
        localStorage.setItem(THEME_STORAGE_KEY, theme);
        this.updateToggleIcon();

        // Dispatch custom event for components like charts
        window.dispatchEvent(new CustomEvent("themechange", { detail: { theme } }));
    }

    toggle() {
        const next = this.currentTheme === "dark" ? "light" : "dark";
        this.setTheme(next);
        return next;
    }

    getTheme() {
        return this.currentTheme;
    }

    updateToggleIcon() {
        const btn = document.getElementById("themeToggleBtn");
        if (!btn) return;

        if (this.currentTheme === "dark") {
            // Sun outline icon for switching to light
            btn.innerHTML = `
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                    <circle cx="12" cy="12" r="4"/>
                    <path d="M12 2v2"/>
                    <path d="M12 20v2"/>
                    <path d="m4.93 4.93 1.41 1.41"/>
                    <path d="m17.66 17.66 1.41 1.41"/>
                    <path d="M2 12h2"/>
                    <path d="M20 12h2"/>
                    <path d="m6.34 17.66-1.41 1.41"/>
                    <path d="m19.07 4.93-1.41 1.41"/>
                </svg>
                <span class="dock-tooltip">Light theme</span>
            `;
            btn.setAttribute("title", "Switch to Light Mode");
            btn.setAttribute("aria-label", "Switch to Light Mode");
        } else {
            // Moon outline icon for switching to dark
            btn.innerHTML = `
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                    <path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>
                </svg>
                <span class="dock-tooltip">Dark theme</span>
            `;
            btn.setAttribute("title", "Switch to Dark Mode");
            btn.setAttribute("aria-label", "Switch to Dark Mode");
        }
    }
}

export const themeManager = new ThemeManager();
