import { existsSync, mkdirSync, rmSync, statSync, symlinkSync, writeFileSync } from 'node:fs'
import { dirname, join, relative, resolve } from 'node:path/posix'

const repo = 'https://github.com/Terry-Wang-Lynx/Hallucination-Lab'
export const srcDir = '.vitepress/cache/pages'

// The sidebar doubles as the list of published pages. Each row has two sources.
const sections = [
  ['Get started', '入门', [
    ['docs/README', 'Overview', '文档首页'],
    ['docs/getting-started/install', 'Installation', '安装'],
    ['docs/getting-started/quickstart', 'Quick start', '快速开始']
  ]],
  ['Tasks', '设计任务', [
    ['examples/README', 'Choose a task', '选择任务'],
    ['examples/denovo/README', 'De novo Design', '从头设计'],
    ['examples/binder/README', 'Protein Binder Design', '蛋白质结合蛋白'],
    ['examples/vhh/README', 'VHH Design', 'VHH 设计'],
    ['examples/ligand_binder/README', 'Ligand Binder Design', '小分子结合蛋白'],
    ['examples/pocket/README', 'Pocket Design', '口袋设计'],
    ['examples/multichain/README', 'Multi-chain Design', '多链设计'],
    ['examples/sbp/README', 'Multi-state Design', '多状态设计'],
    ['examples/sbp/method', 'SBP method', 'SBP 方法'],
    ['examples/sbp/data/README', 'Public statistics', '公开统计']
  ]],
  ['Run and review', '运行与结果', [
    ['docs/user-guide/inputs', 'Inputs', '准备输入'],
    ['docs/user-guide/running', 'Run a task', '运行任务'],
    ['docs/user-guide/results', 'Read results', '读取结果'],
    ['docs/user-guide/report', 'Example output', '输出示例'],
    ['docs/user-guide/faq', 'FAQ', '常见问题']
  ]],
  ['Reference', '参考', [
    ['docs/reference/cli', 'Command line', '命令行'],
    ['docs/reference/api', 'Python API', 'Python API'],
    ['docs/reference/parameters', 'Parameters', '参数']
  ]],
  ['Development', '开发', [
    ['docs/developer-guide/README', 'Developer guide', '开发指南'],
    ['docs/developer-guide/architecture', 'Architecture', '架构'],
    ['docs/developer-guide/math', 'Mathematical definitions', '数学定义'],
    ['examples/engine/README', 'Engine examples', '引擎示例'],
    ['cuda/README', 'CUDA', 'CUDA'],
    ['docs/developer-guide/contributing', 'Contributing', '参与开发'],
    ['AGENTS', 'Agent guide', '智能体指南']
  ]]
]

const pages = new Map()
const sources = new Map()

// Local search indexes by source directory, before VitePress rewrites URLs.
// Use one-line includes so edits to the original files also work in dev mode.
rmSync(srcDir, { recursive: true, force: true })
for (const dir of ['docs/assets', 'examples/sbp/figures']) {
  mkdirSync(dirname(join(srcDir, dir)), { recursive: true })
  symlinkSync(resolve(dir), join(srcDir, dir), 'dir')
}

export function navigation(zh) {
  const sidebar = sections.map(([en, cn, entries]) => ({
    text: zh ? cn : en,
    items: entries.map(([file, en, cn]) => {
      const source = file + (zh ? '.zh-CN.md' : '.md')
      const page = (zh ? 'zh-CN/' : '') + file.replace(/^docs\//, '').replace(/README$/, 'index') + '.md'
      const dir = dirname(join(srcDir, page))
      if (!existsSync(source)) throw new Error(`Missing documentation: ${source}`)
      mkdirSync(dir, { recursive: true })
      writeFileSync(join(srcDir, page), `<!--@include: ${relative(dir, source)}-->\n`)
      pages.set(source, page)
      sources.set(page, source)
      return { text: zh ? cn : en, link: '/' + page.replace(/index\.md$/, '').replace(/\.md$/, '.html') }
    })
  }))
  const root = zh ? '/zh-CN/' : '/'
  const nav = [
    { text: zh ? '入门' : 'Guide', link: root + 'getting-started/install.html' },
    { text: zh ? '任务' : 'Tasks', link: root + 'examples/' },
    { text: zh ? '参考' : 'Reference', link: root + 'reference/cli.html' },
    { text: 'GitHub', link: repo }
  ]
  return { sidebar, nav }
}

// Resolve Markdown against the repository tree, not the include directory.
export function repositoryLinks(md) {
  md.core.ruler.after('inline', 'repository-links', ({ tokens, env }) => {
    const source = sources.get(env.relativePath)
    if (!source) return

    function resolveLink(url, image = false) {
      if (/^(?:#|\/|[a-z]+:)/i.test(url)) return url
      const [, file, suffix] = url.match(/^([^?#]*)(.*)$/)
      const path = join(dirname(source), file)
      if (image) return './' + relative(dirname(env.relativePath), path) + suffix
      if (pages.has(path)) return '/' + pages.get(path) + suffix
      if (path === 'README.md') return repo + suffix
      if (!existsSync(path)) throw new Error(`Broken link in ${source}: ${url}`)
      const kind = statSync(path).isDirectory() ? 'tree' : 'blob'
      return `${repo}/${kind}/main/${path}${suffix}`
    }

    for (const block of tokens) {
      if (block.type === 'html_block') {
        block.content = block.content.replace(/(<img\b[^>]*\bsrc=")([^"]+)"/gi,
          (_, prefix, src) => prefix + resolveLink(src, true) + '"')
      }
      for (const token of block.children ?? []) {
        if (token.type === 'link_open') token.attrSet('href', resolveLink(token.attrGet('href')))
        if (token.type === 'image') token.attrSet('src', resolveLink(token.attrGet('src'), true))
      }
    }
  })
}
