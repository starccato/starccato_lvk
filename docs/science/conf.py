project = "STARCCATO-LVK"
html_title = project
html_theme = "furo"
html_show_copyright = False
html_show_sourcelink = False
html_show_sphinx = False
html_copy_source = False
html_static_path = ["_static"]
html_css_files = ["science.css"]
html_extra_path = ["blip.html"]
html_use_index = False
templates_path = ["_templates"]
exclude_patterns = ["_build", "tools"]
html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": "#00685e",
        "color-brand-content": "#00685e",
        "color-foreground-primary": "#173449",
        "color-background-secondary": "#f5f8fa",
    },
    "dark_css_variables": {
        "color-brand-primary": "#64d5bf",
        "color-brand-content": "#64d5bf",
    },
}
html_sidebars = {
    "**": [
        "sidebar/scroll-start.html",
        "sidebar-brand.html",
        "sidebar/search.html",
        "sidebar/navigation.html",
        "sidebar-links.html",
        "sidebar/scroll-end.html",
    ]
}
