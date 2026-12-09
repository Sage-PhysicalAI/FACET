[English](self-hosting.md) | [简体中文](self-hosting.zh.md)

# Self-host 部署

文档站由 MkDocs Material 构建。产物是 `site/` 下的纯静态 HTML、CSS、JavaScript、SVG 和浏览器端搜索索引，不需要数据库或 Python runtime。

站点禁用了远程字体，所有插图都在仓库中；正常阅读与搜索不依赖外网。

## 本地预览

```bash
python -m pip install -e '.[docs]'
mkdocs serve
```

`[docs]` extra 安装站点需要的全部 Python 包：`mkdocs-material`，以及 `mkdocs.yml` 用到的 `mkdocs-static-i18n` 插件。打开 `http://localhost:8000`，文件变化会自动重建。

!!! warning
    `mkdocs serve` 只用于预览，不应直接暴露为生产服务。

!!! note "缺少 `mkdocs-static-i18n` 的环境"
    没有安装这个插件的环境（例如官方的 `squidfunk/mkdocs-material` 镜像，它只安装 MkDocs Material 自身的 extras）会在加载配置时报 `The "i18n" plugin is not installed`。不想安装本地 Python 依赖时，直接用下文的 `Dockerfile.docs` 构建静态站。

## 构建静态站

```bash
SITE_URL=https://docs.example.com/ mkdocs build --strict
```

`SITE_URL` 省略时取 `mkdocs.yml` 中的默认值 `http://localhost:8000/`；注意
`Dockerfile.docs` 的 build-arg 默认是 `http://localhost:8080/`，两者端口不同，正式部署时
应始终显式传入。

任何静态 Web Server 都可以发布 `site/`：

```bash
python -m http.server --directory site 8080
```

`--strict` 把每一条 WARNING 都当作构建失败。MkDocs 1.6 默认把"页面没有列入 `nav`"和"无法识别的相对链接"只报 INFO，而本仓库的 `mkdocs.yml` 把这两项设成了 `warn`（`validation.omitted_files` 与 `validation.unrecognized_links`），因此下列情况都会使 `mkdocs build --strict` 失败：

- `docs/` 下的 Markdown 页面没有列入 `nav`；
- 相对链接指向不存在的文件；
- 相对链接的目标路径没有扩展名、看起来不是文件，例如指向某个目录的 `installation/`；
- `nav` 引用了不存在的文件。

指向不存在锚点的链接，以及指向被 `exclude_docs` 排除的文件的链接，只报告 INFO，不会使构建失败。这条检查适合放在 CI 里。

## Docker + Nginx

仓库包含 multi-stage [Dockerfile](https://github.com/Sage-PhysicalAI/FACET/blob/main/DFP/Dockerfile.docs)：第一阶段构建站点（安装 `mkdocs-material` 与 `mkdocs-static-i18n`，复制 `scripts/mkdocs_hooks.py`，然后执行 `mkdocs build --strict`），最终镜像只包括非特权 Nginx 和静态文件。Nginx 配置位于仓库的 `deploy/nginx.conf`，缓存策略和安全响应头可在那里调整。

```bash
docker build -f Dockerfile.docs \
  --build-arg SITE_URL=https://docs.example.com/ \
  -t dfp-docs:latest .

docker run --rm -p 8080:8080 dfp-docs:latest
```

或使用 Compose：

```bash
SITE_URL=https://docs.example.com/ \
  docker compose -f compose.docs.yaml up --build -d
```

`compose.docs.yaml` 把容器的 `8080` 端口映射到宿主机的 `8080`，并以 `restart: unless-stopped` 启动服务：除非被显式停止，容器退出或 Docker 重启后都会自动重启。

浏览 `http://localhost:8080`，或让现有反向代理转发到该端口。

## 反向代理示例

主机上的 Nginx：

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

建议使用独立 host。若必须部署在 `/dfp/` 子路径，构建时把 `SITE_URL` 设置为完整子路径，并在反向代理中保留或正确重写该前缀。

## CI 构建建议

最小检查：

```bash
python -m pip install -e '.[docs]'
SITE_URL=https://docs.example.com/ mkdocs build --strict
```

然后把 `site/` 作为 artifact、同步到对象存储，或交给容器镜像阶段。部署不需要把源代码、数据集、S3 凭据文件或 DFP runtime 一起复制到 Web Server。

## 更新文档

导航在仓库根目录的 `mkdocs.yml` 中显式维护。新增页面后：

1. 把 Markdown 放入 `docs/`。`mkdocs.yml` 的 `exclude_docs` 排除了 `docs/superpowers/`，该目录不进入站点，新页面不要放在那里。除 Markdown 外，`docs/` 下的其他文件会原样复制进 `site/`，不想发布的文件同样要用 `exclude_docs` 排除；
2. 将页面加入 `nav`，漏掉时 `mkdocs build --strict` 失败（见上文）；
3. 避免引入 CDN 脚本或远程字体；
4. 运行 `mkdocs build --strict`；
5. 在浅色、深色和窄屏模式下检查图表与表格。

构建还依赖 `scripts/mkdocs_hooks.py`（登记在 `mkdocs.yml` 的 `hooks` 中）：它把标题 id 设为与 GitHub 一致的规则，因此引用中文标题的锚点在站点和 GitHub 上都可用；它同时去掉每页开头的语言切换行。用容器构建时，`Dockerfile.docs` 会把这个脚本一起复制进镜像。
