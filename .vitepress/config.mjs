import { writeFileSync } from 'node:fs'
import { slug } from 'github-slugger'
import { defineConfig } from 'vitepress'
import { navigation, repositoryLinks, srcDir } from './pages.mjs'

export default defineConfig({
  title: 'Hallucination Lab',
  base: '/Hallucination-Lab/',
  srcDir,
  locales: {
    root: {
      label: 'English', lang: 'en',
      description: 'Installation, task guides, results and developer reference for Hallucination Lab.',
      themeConfig: navigation(false)
    },
    'zh-CN': {
      label: '简体中文', lang: 'zh-CN',
      description: 'Hallucination Lab 安装、任务指南、结果解读和开发参考。',
      themeConfig: {
        ...navigation(true),
        notFound: { title: '找不到页面', quote: '请检查网址，或从文档首页查找。', linkText: '返回文档首页' },
        outline: { label: '本页目录' },
        docFooter: { prev: '上一页', next: '下一页' },
        sidebarMenuLabel: '目录',
        returnToTopLabel: '回到顶部',
        langMenuLabel: '切换语言',
        skipToContentLabel: '跳转到正文',
        darkModeSwitchLabel: '外观',
        lightModeSwitchTitle: '切换到浅色模式',
        darkModeSwitchTitle: '切换到深色模式'
      }
    }
  },
  themeConfig: {
    notFound: { title: 'Page not found', quote: 'Check the address or start from the documentation overview.', linkText: 'Open documentation' },
    search: {
      provider: 'local',
      options: {
        miniSearch: {
          options: {
            tokenize: text => Array.from(
              new Intl.Segmenter('zh', { granularity: 'word' }).segment(text.replace(/[._]/g, ' '))
            ).filter(s => s.isWordLike).map(s => s.segment)
          }
        },
        locales: {
          'zh-CN': {
            translations: {
              button: { buttonText: '搜索', buttonAriaLabel: '搜索文档' },
              modal: {
                displayDetails: '显示详情',
                resetButtonTitle: '清空搜索',
                backButtonTitle: '关闭搜索',
                noResultsText: '未找到相关结果',
                footer: { selectText: '选择', navigateText: '切换', closeText: '关闭' }
              }
            }
          }
        }
      }
    }
  },
  markdown: {
    anchor: { slugify: slug },
    codeCopyButtonTitle: 'Copy code / 复制代码',
    config: repositoryLinks
  },
  transformPageData({ relativePath, frontmatter }) {
    const path = relativePath.replace(/^zh-CN\//, '')
    if (path === 'index.md' || path === 'examples/index.md') {
      frontmatter.aside = false
      frontmatter.pageClass = path === 'index.md' ? 'overview' : 'tasks'
    }
  },
  buildEnd({ outDir }) {
    // Preserve the original Chinese documentation URL.
    writeFileSync(`${outDir}/index.zh-CN.html`,
      '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Hallucination Lab</title><meta http-equiv="refresh" content="0;url=./zh-CN/"><a href="./zh-CN/">简体中文</a></html>')
  }
})
