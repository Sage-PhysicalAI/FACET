[English](self-hosting.md) | [简体中文](self-hosting.zh.md)

# Self-hosting

The documentation site is built with MkDocs Material. The output is purely static HTML, CSS, JavaScript, SVG and a browser-side search index under `site/`; no database or Python runtime is needed.

Remote fonts are disabled and all illustrations live in the repository; normal reading and search do not depend on an external network.

## Local preview

```bash
python -m pip install -e '.[docs]'
mkdocs serve
```

The `[docs]` extra installs all the Python packages the site needs: `mkdocs-material`, and the `mkdocs-static-i18n` plugin used by `mkdocs.yml`. Open `http://localhost:8000`; the site is rebuilt automatically when files change.

!!! warning
    `mkdocs serve` is for preview only; do not expose it directly as a production service.

!!! note "Environments without `mkdocs-static-i18n`"
    In an environment where this plugin is not installed (for example, the official `squidfunk/mkdocs-material` image, which installs only the extras of MkDocs Material itself), loading the configuration fails with `The "i18n" plugin is not installed`. If you do not want to install local Python dependencies, build the static site directly with the `Dockerfile.docs` below.

## Building the static site

```bash
SITE_URL=https://docs.example.com/ mkdocs build --strict
```

When `SITE_URL` is omitted, the default in `mkdocs.yml` is used, `http://localhost:8000/`; note that the default build-arg of `Dockerfile.docs` is `http://localhost:8080/`. The two ports differ, so always pass it explicitly in a production deployment.

Any static web server can serve `site/`:

```bash
python -m http.server --directory site 8080
```

`--strict` treats every WARNING as a build failure. By default, MkDocs 1.6 reports "a page is not listed in `nav`" and "unrecognized relative links" at INFO level only, but the `mkdocs.yml` of this repository sets both to `warn` (`validation.omitted_files` and `validation.unrecognized_links`), so each of the following makes `mkdocs build --strict` fail:

- a Markdown page under `docs/` is not listed in `nav`;
- a relative link points to a file that does not exist;
- the target path of a relative link has no extension and does not look like a file, for example `installation/` pointing at a directory;
- `nav` references a file that does not exist.

Links to anchors that do not exist, and links to files excluded by `exclude_docs`, are reported at INFO level only and do not fail the build. This check is well suited to CI.

## Docker + Nginx

The repository contains a multi-stage [Dockerfile](https://github.com/Sage-PhysicalAI/FACET/blob/main/DFP/Dockerfile.docs): the first stage builds the site (installs `mkdocs-material` and `mkdocs-static-i18n`, copies `scripts/mkdocs_hooks.py`, then runs `mkdocs build --strict`), and the final image contains only an unprivileged Nginx and the static files. The Nginx configuration is `deploy/nginx.conf` in the repository; caching policies and security response headers can be adjusted there.

```bash
docker build -f Dockerfile.docs \
  --build-arg SITE_URL=https://docs.example.com/ \
  -t dfp-docs:latest .

docker run --rm -p 8080:8080 dfp-docs:latest
```

Or use Compose:

```bash
SITE_URL=https://docs.example.com/ \
  docker compose -f compose.docs.yaml up --build -d
```

`compose.docs.yaml` maps port `8080` of the container to `8080` on the host and starts the service with `restart: unless-stopped`: unless it is stopped explicitly, the container restarts automatically after it exits or after Docker restarts.

Browse `http://localhost:8080`, or have an existing reverse proxy forward to that port.

## Reverse proxy examples

Nginx on the host:

```nginx
server {
    listen 443 ssl;
    server_name docs.example.com;

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

A dedicated host is recommended. If you must deploy under the `/dfp/` sub-path, set `SITE_URL` to the full sub-path at build time, and preserve or correctly rewrite that prefix in the reverse proxy.

## CI build recommendations

Minimal check:

```bash
python -m pip install -e '.[docs]'
SITE_URL=https://docs.example.com/ mkdocs build --strict
```

Then publish `site/` as an artifact, sync it to object storage, or hand it to the container image stage. The deployment does not require copying the source code, datasets, the S3 credentials file or the DFP runtime to the web server.

## Updating the documentation

The navigation is maintained explicitly in `mkdocs.yml` at the repository root. After you add a page:

1. Put the Markdown file under `docs/`. The `exclude_docs` setting in `mkdocs.yml` excludes `docs/superpowers/`, which does not enter the site; do not put new pages there. Files under `docs/` other than Markdown are copied into `site/` as they are, so files you do not want to publish must be excluded with `exclude_docs` as well;
2. Add the page to `nav`; if it is missed, `mkdocs build --strict` fails (see above);
3. Avoid introducing CDN scripts or remote fonts;
4. Run `mkdocs build --strict`;
5. Check diagrams and tables in light mode, dark mode and narrow-screen mode.

The build also depends on `scripts/mkdocs_hooks.py` (registered under `hooks` in `mkdocs.yml`): it assigns heading ids by the same rule as GitHub, so anchors that reference Chinese headings work both on the site and on GitHub; it also removes the language-switch line at the top of every page. When you build with the container, `Dockerfile.docs` copies this script into the image as well.
