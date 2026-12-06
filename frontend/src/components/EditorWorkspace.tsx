import { Suspense, lazy, useCallback, useEffect, useMemo, useState } from 'react';
import {
  BottomNavigation,
  BottomNavigationAction,
  Box,
  Drawer,
  Fab,
  Paper,
  Tooltip,
  useMediaQuery,
} from '@mui/material';
import ViewSidebarOutlinedIcon from '@mui/icons-material/ViewSidebarOutlined';
import TuneOutlinedIcon from '@mui/icons-material/TuneOutlined';
import SearchOutlinedIcon from '@mui/icons-material/SearchOutlined';
import SmartToyOutlinedIcon from '@mui/icons-material/SmartToyOutlined';
import { useQuery } from '@tanstack/react-query';
import type { PDFDocumentProxy } from 'pdfjs-dist';
import {
  ApiError,
  editPdf,
  extractText,
  fetchOcrJob,
  fetchPdfBytes,
  fetchSignedDownloadUrl,
  fetchTables,
  fetchTextBlocks,
  fetchTranslationJob,
  startOcrJob,
  startTranslationJob,
  uploadFile,
} from '../api/client';
import { useEditorStore } from '../store/useEditorStore';
import type { ChatToolProposal, PageSearchResult } from '../types';
import { extractPageSearchMatches, loadPdfDocument } from '../utils/pdfjs';
import { FooterNotice } from './FooterNotice';
import { PdfCanvas } from './PdfCanvas';
import { RightPanel } from './RightPanel';
import { ThumbnailRail } from './ThumbnailRail';
import { TopBar } from './TopBar';

const CommandPalette = lazy(() =>
  import('./CommandPalette').then((m) => ({ default: m.CommandPalette })),
);
const ChatPanel = lazy(() =>
  import('./ChatPanel').then((m) => ({ default: m.ChatPanel })),
);

function parseOptionalPageList(raw: string): number[] | undefined {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  const pages: number[] = [];
  for (const part of trimmed.split(',')) {
    const token = part.trim();
    if (!token) continue;
    if (token.includes('-')) {
      const [a, b] = token.split('-').map((x) => Number(x.trim()));
      if (Number.isInteger(a) && Number.isInteger(b) && a >= 1 && b >= a) {
        for (let i = a; i <= b; i += 1) pages.push(i);
      }
    } else {
      const n = Number(token);
      if (Number.isInteger(n) && n >= 1) pages.push(n);
    }
  }
  return pages.length > 0 ? pages : undefined;
}

interface EditorWorkspaceProps {
  onUploadPrimary: (file: File) => Promise<void>;
}

export function EditorWorkspace({ onUploadPrimary }: EditorWorkspaceProps) {
  const history = useEditorStore((s) => s.history);
  const historyIndex = useEditorStore((s) => s.historyIndex);
  const originalFileName = useEditorStore((s) => s.originalFileName);
  const viewRotation = useEditorStore((s) => s.viewRotation);
  const searchQuery = useEditorStore((s) => s.searchQuery);
  const searchOpen = useEditorStore((s) => s.searchOpen);
  const zoom = useEditorStore((s) => s.zoom);
  const selectedPage = useEditorStore((s) => s.selectedPage);
  const mobileThumbnailsOpen = useEditorStore((s) => s.mobileThumbnailsOpen);
  const mobileSheetOpen = useEditorStore((s) => s.mobileSheetOpen);
  const chatOpen = useEditorStore((s) => s.chatOpen);
  const clickToEditActive = useEditorStore((s) => s.clickToEditActive);
  const activeTab = useEditorStore((s) => s.activeTab);

  const loadInitialVersion = useEditorStore((s) => s.loadInitialVersion);
  const pushVersion = useEditorStore((s) => s.pushVersion);
  const undo = useEditorStore((s) => s.undo);
  const redo = useEditorStore((s) => s.redo);
  const setActiveTab = useEditorStore((s) => s.setActiveTab);
  const setSearchQuery = useEditorStore((s) => s.setSearchQuery);
  const setSearchOpen = useEditorStore((s) => s.setSearchOpen);
  const setCommandPaletteOpen = useEditorStore((s) => s.setCommandPaletteOpen);
  const setMobileThumbnailsOpen = useEditorStore((s) => s.setMobileThumbnailsOpen);
  const setMobileSheetOpen = useEditorStore((s) => s.setMobileSheetOpen);
  const setChatOpen = useEditorStore((s) => s.setChatOpen);
  const setSelectedTextBlock = useEditorStore((s) => s.setSelectedTextBlock);
  const setZoom = useEditorStore((s) => s.setZoom);
  const setBusyMessage = useEditorStore((s) => s.setBusyMessage);
  const resetDocument = useEditorStore((s) => s.resetDocument);
  const showToast = useEditorStore((s) => s.showToast);

  const currentVersion = historyIndex >= 0 ? history[historyIndex] : undefined;
  const activeFileId = currentVersion?.file_id;

  const isMobile = useMediaQuery('(max-width:899px)');
  const [pdfDoc, setPdfDoc] = useState<PDFDocumentProxy | null>(null);
  const [pageScrollSignal, setPageScrollSignal] = useState<{ page: number; seq: number } | null>(
    null,
  );
  const [searchResults, setSearchResults] = useState<PageSearchResult[]>([]);

  const isEncrypted = Boolean(currentVersion?.is_encrypted);
  const { data: pdfBytes, error: pdfBytesError } = useQuery({
    queryKey: ['pdf-bytes', activeFileId],
    queryFn: () => fetchPdfBytes(activeFileId!),
    enabled: Boolean(activeFileId) && !isEncrypted,
  });

  useEffect(() => {
    if (pdfBytesError instanceof ApiError && pdfBytesError.code === 'FILE_NOT_FOUND') {
      showToast('Session expired, please upload again.', 'warning');
      resetDocument();
    }
  }, [pdfBytesError, resetDocument, showToast]);

  const blocksPageParam =
    currentVersion && currentVersion.is_scanned_hint && currentVersion.page_count > 5 && activeTab !== 'translate'
      ? selectedPage
      : undefined;
  const { data: textBlocks = [], isFetching: textBlocksLoading } = useQuery({
    queryKey: ['text-blocks', activeFileId, blocksPageParam ?? 'all'],
    queryFn: () => fetchTextBlocks(activeFileId!, blocksPageParam),
    enabled:
      Boolean(activeFileId) &&
      !isEncrypted &&
      (activeTab === 'text' || activeTab === 'translate' || clickToEditActive),
  });

  useEffect(() => {
    if (!pdfBytes || isEncrypted) {
      setPdfDoc(null);
      return;
    }
    let cancelled = false;
    let loadedDoc: PDFDocumentProxy | null = null;

    loadPdfDocument(pdfBytes)
      .then((doc) => {
        if (cancelled) {
          doc.destroy();
          return;
        }
        loadedDoc = doc;
        setPdfDoc(doc);
      })
      .catch(() => {
        if (!cancelled) {
          showToast('Could not render PDF document.', 'error');
        }
      });

    return () => {
      cancelled = true;
      if (loadedDoc) {
        loadedDoc.destroy();
      }
    };
  }, [pdfBytes, isEncrypted, showToast]);

  useEffect(() => {
    if (!pdfDoc || !searchQuery.trim()) {
      setSearchResults([]);
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      const results: PageSearchResult[] = [];
      for (let p = 1; p <= pdfDoc.numPages; p += 1) {
        if (cancelled) return;
        const page = await pdfDoc.getPage(p);
        const matches = await extractPageSearchMatches(page, searchQuery, viewRotation);
        if (matches.length > 0) {
          results.push({ pageNumber: p, matches });
        }
      }
      if (!cancelled) {
        setSearchResults(results);
      }
    }, 180);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [pdfDoc, searchQuery, viewRotation]);

  const totalSearchMatches = useMemo(
    () => searchResults.reduce((acc, r) => acc + r.matches.length, 0),
    [searchResults],
  );

  useEffect(() => {
    if (!searchOpen) return;
    setActiveTab('view');
    if (isMobile) setMobileSheetOpen(true);
    const t = window.setTimeout(() => {
      const input = document.querySelector<HTMLInputElement>('[data-testid="search-input"]');
      input?.focus();
    }, 120);
    return () => window.clearTimeout(t);
  }, [searchOpen, isMobile, setActiveTab, setMobileSheetOpen]);

  const handleEditOperation = useCallback(
    async (op: string, payload: Record<string, unknown>, label: string) => {
      if (!activeFileId) return;
      try {
        setBusyMessage(label);
        const nextVersion = await editPdf(op, { file_id: activeFileId, ...payload });
        pushVersion(nextVersion);
        showToast(label, 'success');
      } catch (err) {
        if (err instanceof ApiError && err.code === 'FILE_NOT_FOUND') {
          showToast('Session expired, please upload again.', 'warning');
          resetDocument();
          return;
        }
        const msg = err instanceof ApiError ? err.message : 'Operation failed.';
        showToast(msg, 'error');
      } finally {
        setBusyMessage(null);
      }
    },
    [activeFileId, pushVersion, resetDocument, setBusyMessage, showToast],
  );

  const handleReorderPage = useCallback(
    async (fromPage: number, toPage: number) => {
      if (!currentVersion || fromPage === toPage) return;
      if (toPage < 1 || toPage > currentVersion.page_count) return;
      const order = Array.from({ length: currentVersion.page_count }, (_, i) => i + 1);
      const [moved] = order.splice(fromPage - 1, 1);
      order.splice(toPage - 1, 0, moved);
      await handleEditOperation(
        'reorder',
        { order },
        `Moved page ${fromPage} to position ${toPage}`,
      );
    },
    [currentVersion, handleEditOperation],
  );

  const handleUploadSecondaryAndRun = useCallback(
    async (
      file: File,
      mode: 'merge' | 'insert',
      options?: { atPage?: number; sourceRange?: string },
    ) => {
      if (!activeFileId) return;
      try {
        setBusyMessage(mode === 'merge' ? 'Merging PDF...' : 'Inserting pages...');
        const second = await uploadFile(file);
        if (mode === 'merge') {
          const nextVersion = await editPdf('merge', {
            file_id: activeFileId,
            other_file_ids: [second.file_id],
          });
          pushVersion(nextVersion);
          showToast(`Merged "${file.name}" (${nextVersion.page_count} total pages)`, 'success');
        } else {
          const sourcePages = options?.sourceRange
            ? parseOptionalPageList(options.sourceRange)
            : undefined;
          const nextVersion = await editPdf('insert', {
            file_id: activeFileId,
            source_file_id: second.file_id,
            at_page: options?.atPage ?? 0,
            ...(sourcePages ? { source_pages: sourcePages } : {}),
          });
          pushVersion(nextVersion);
          showToast(`Inserted pages from "${file.name}"`, 'success');
        }
      } catch (err) {
        if (err instanceof ApiError && err.code === 'FILE_NOT_FOUND') {
          showToast('Session expired, please upload again.', 'warning');
          resetDocument();
          return;
        }
        const msg = err instanceof ApiError ? err.message : 'Operation failed.';
        showToast(msg, 'error');
      } finally {
        setBusyMessage(null);
      }
    },
    [activeFileId, pushVersion, resetDocument, setBusyMessage, showToast],
  );

  const handleJumpToPage = useCallback(
    (page: number) => {
      setPageScrollSignal((prev) => ({ page, seq: (prev?.seq ?? 0) + 1 }));
      if (isMobile) setMobileThumbnailsOpen(false);
    },
    [isMobile, setMobileThumbnailsOpen],
  );

  const handleDownload = useCallback(async () => {
    if (!currentVersion) return;
    try {
      const signedUrl = await fetchSignedDownloadUrl(currentVersion.file_id, false);
      const link = document.createElement('a');
      link.href = signedUrl;
      const base = (originalFileName || 'document').replace(/\.[^.]+$/, '');
      link.download = `${base}-edited.pdf`;
      document.body.appendChild(link);
      link.click();
      link.remove();
    } catch (err) {
      if (err instanceof ApiError && err.code === 'FILE_NOT_FOUND') {
        showToast('Session expired, please upload again.', 'warning');
        resetDocument();
        return;
      }
      showToast('Could not generate signed download link.', 'error');
    }
  }, [currentVersion, originalFileName, resetDocument, showToast]);

  const handleExecuteToolProposal = useCallback(
    async (proposal: ChatToolProposal) => {
      if (!activeFileId) return;
      const { tool_name: tool, args } = proposal;

      if (tool === 'rotate_pages') {
        await handleEditOperation(
          'rotate',
          { pages: args.pages, angle: args.angle },
          `Rotated page(s) by ${args.angle}°`,
        );
      } else if (tool === 'delete_pages') {
        await handleEditOperation('delete', { pages: args.pages }, 'Deleted selected page(s)');
      } else if (tool === 'reorder_pages') {
        await handleEditOperation('reorder', { order: args.order }, 'Reordered pages');
      } else if (tool === 'compress_pdf') {
        await handleEditOperation(
          'compress',
          {
            subset_fonts: args.subset_fonts ?? true,
            clean_contents: args.clean_contents ?? true,
            remove_embedded_files: args.remove_embedded_files ?? false,
          },
          'Compressed PDF',
        );
      } else if (tool === 'add_watermark') {
        await handleEditOperation(
          'watermark_text',
          { text: args.text, opacity: args.opacity ?? 0.25, rotation: args.rotation ?? 45 },
          `Added watermark "${args.text}"`,
        );
      } else if (tool === 'search_text') {
        setSearchQuery(String(args.query || ''));
        setSearchOpen(true);
        showToast(`Searching for "${args.query}"`, 'info');
      } else if (tool === 'extract_text') {
        const res = await extractText(activeFileId, (args.format as 'plain') || 'plain');
        const preview = (typeof res === 'string' ? res : JSON.stringify(res)).slice(0, 140);
        showToast(`Extracted text: ${preview}`, 'success');
        setActiveTab('text');
      } else if (tool === 'extract_tables') {
        const tables = await fetchTables(activeFileId);
        showToast(`Detected ${tables.length} table(s). Open Text → Tables & Export.`, 'success');
        setActiveTab('text');
      } else if (tool === 'change_font') {
        const blocks = await fetchTextBlocks(activeFileId, Number(args.page || 1));
        if (blocks.length > 0) {
          const blk = blocks[0];
          await handleEditOperation(
            'edit_text_block',
            {
              page: blk.page,
              box: blk.bbox,
              new_text: blk.text,
              font: String(args.font || 'noto-serif'),
              size: blk.size,
              color: blk.color,
              align: blk.align || 'left',
            },
            `Changed font to ${args.font}`,
          );
        }
      } else if (tool === 'translate_pdf') {
        setBusyMessage('Translating PDF...');
        try {
          const job = await startTranslationJob({
            file_id: activeFileId,
            target_language: String(args.target_language || 'hi'),
            scope: (args.scope as 'whole' | 'range' | 'block') || 'whole',
            mode: (args.mode as 'replace' | 'copy' | 'bilingual') || 'replace',
            page_range: args.page_range ? String(args.page_range) : undefined,
          });
          for (let i = 0; i < 120; i += 1) {
            const latest = await fetchTranslationJob(job.job_id);
            if (latest.status === 'completed' && latest.result_metadata) {
              pushVersion(latest.result_metadata);
              showToast('Translation applied', 'success');
              return;
            }
            if (latest.status === 'failed' || latest.status === 'cancelled') {
              throw new ApiError(latest.error || 'Translation failed', 'AI_ERROR', 400);
            }
            await new Promise((r) => setTimeout(r, 250));
          }
        } finally {
          setBusyMessage(null);
        }
      } else if (tool === 'run_ocr') {
        setBusyMessage('Running OCR...');
        try {
          const job = await startOcrJob({
            file_id: activeFileId,
            language: (args.language as 'eng' | 'hin' | 'eng+hin') || 'eng',
            output_mode: (args.output_mode as 'searchable_pdf' | 'text_only') || 'searchable_pdf',
            dpi: Number(args.dpi || 250),
          });
          for (let i = 0; i < 120; i += 1) {
            const latest = await fetchOcrJob(job.job_id);
            if (latest.status === 'completed') {
              if (latest.result_metadata) pushVersion(latest.result_metadata);
              showToast('OCR completed', 'success');
              return;
            }
            if (latest.status === 'failed') {
              throw new ApiError(latest.error || 'OCR failed', 'OCR_ERROR', 400);
            }
            await new Promise((r) => setTimeout(r, 250));
          }
        } finally {
          setBusyMessage(null);
        }
      }
    },
    [
      activeFileId,
      handleEditOperation,
      pushVersion,
      setActiveTab,
      setBusyMessage,
      setSearchOpen,
      setSearchQuery,
      showToast,
    ],
  );

  // Global keyboard shortcuts (Ctrl+K, Ctrl+F, Ctrl+Z, Ctrl+Y, +/-)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!currentVersion) return;
      const mod = e.ctrlKey || e.metaKey;
      const target = e.target as HTMLElement | null;
      const inInput =
        target?.tagName === 'INPUT' ||
        target?.tagName === 'TEXTAREA' ||
        target?.isContentEditable;

      if (mod && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCommandPaletteOpen(true);
        return;
      }
      if (mod && e.key.toLowerCase() === 'f') {
        e.preventDefault();
        setSearchOpen(true);
        return;
      }
      if (mod && e.key.toLowerCase() === 'z' && !e.shiftKey && !inInput) {
        e.preventDefault();
        undo();
        return;
      }
      if (((mod && e.key.toLowerCase() === 'y') || (mod && e.shiftKey && e.key.toLowerCase() === 'z')) && !inInput) {
        e.preventDefault();
        redo();
        return;
      }
      if (!inInput && (e.key === '=' || e.key === '+')) {
        e.preventDefault();
        setZoom(zoom + 0.15);
      } else if (!inInput && e.key === '-') {
        e.preventDefault();
        setZoom(zoom - 0.15);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [currentVersion, setCommandPaletteOpen, setSearchOpen, undo, redo, setZoom, zoom]);

  if (!currentVersion) return null;

  return (
    <Box
      data-testid="editor-workspace"
      sx={{
        height: '100dvh',
        maxWidth: '100vw',
        display: 'flex',
        flexDirection: 'column',
        bgcolor: 'background.default',
        overflow: 'hidden',
      }}
    >
      <TopBar onUploadNew={onUploadPrimary} />

      <Box sx={{ flex: 1, minHeight: 0, display: 'flex', overflow: 'hidden', position: 'relative' }}>
        {/* Left thumbnails: permanent rail on desktop, Drawer on mobile */}
        {!isMobile ? (
          <Box
            component="nav"
            aria-label="Page thumbnails"
            sx={{
              width: 190,
              flexShrink: 0,
              borderRight: 1,
              borderColor: 'divider',
              bgcolor: 'background.paper',
            }}
          >
            <ThumbnailRail
              pdfDoc={pdfDoc}
              pageCount={currentVersion.page_count}
              onJumpToPage={handleJumpToPage}
              onReorderPage={handleReorderPage}
            />
          </Box>
        ) : (
          <Drawer
            anchor="left"
            open={mobileThumbnailsOpen}
            onClose={() => setMobileThumbnailsOpen(false)}
            PaperProps={{ sx: { width: 220, pb: 'env(safe-area-inset-bottom)' } }}
          >
            <ThumbnailRail
              pdfDoc={pdfDoc}
              pageCount={currentVersion.page_count}
              onJumpToPage={handleJumpToPage}
              onReorderPage={handleReorderPage}
            />
          </Drawer>
        )}

        {/* Center PDF Canvas */}
        <PdfCanvas
          pdfDoc={pdfDoc}
          pages={currentVersion.pages}
          isEncrypted={isEncrypted}
          searchResults={searchResults}
          textBlocks={textBlocks}
          pageScrollSignal={pageScrollSignal}
          onSelectTextBlock={(blk) => {
            setSelectedTextBlock(blk);
            if (isMobile && !useEditorStore.getState().inPlaceEditActive) setMobileSheetOpen(true);
          }}
          onInPlaceCommit={async (blk, newText) => {
            await handleEditOperation(
              'edit_text_block',
              {
                page: blk.page,
                box: blk.bbox,
                new_text: newText,
                font: blk.font || 'noto-sans',
                size: blk.size || 12,
                color: blk.color || '#111827',
                align: blk.align || 'left',
              },
              'Edited text in place',
            );
            setSelectedTextBlock(null);
          }}
          onCancelInPlace={() => setSelectedTextBlock(null)}
        />

        {/* Right options panel (or bottom sheet on mobile) */}
        <RightPanel
          fileId={currentVersion.file_id}
          pageCount={currentVersion.page_count}
          sizeBytes={currentVersion.size_bytes}
          isScannedHint={currentVersion.is_scanned_hint}
          isEncrypted={isEncrypted}
          formsCount={currentVersion.forms_count ?? 0}
          optimizeStats={currentVersion.optimize_stats}
          searchResults={searchResults}
          totalSearchMatches={totalSearchMatches}
          textBlocks={textBlocks}
          textBlocksLoading={textBlocksLoading}
          onJumpToPage={handleJumpToPage}
          onEditOperation={handleEditOperation}
          onPushExternalVersion={(ver) => pushVersion(ver)}
          onOpenConvertedPdf={(ver, name) => loadInitialVersion(ver, name)}
          onUploadSecondaryAndRun={handleUploadSecondaryAndRun}
          onReorderPage={handleReorderPage}
        />

        {/* Floating Chat Button (bottom-right) */}
        {!chatOpen && (
          <Tooltip title="Open AI Chat Assistant">
            <Fab
              color="primary"
              aria-label="Open AI Chat Assistant"
              data-testid="chat-fab"
              onClick={() => setChatOpen(true)}
              sx={{
                position: 'fixed',
                right: { xs: 16, md: 24 },
                bottom: {
                  xs: 'calc(116px + env(safe-area-inset-bottom))',
                  md: 48,
                },
                zIndex: (theme) => theme.zIndex.appBar + 1,
                minWidth: 56,
                minHeight: 56,
              }}
            >
              <SmartToyOutlinedIcon />
            </Fab>
          </Tooltip>
        )}
      </Box>

      {/* Mobile Bottom Navigation */}
      {isMobile && (
        <Paper
          component="nav"
          aria-label="Mobile quick navigation"
          elevation={3}
          data-testid="mobile-bottom-nav"
          sx={{
            flexShrink: 0,
            borderTop: 1,
            borderColor: 'divider',
            pb: 'env(safe-area-inset-bottom)',
          }}
        >
          <BottomNavigation
            showLabels
            value={mobileThumbnailsOpen ? 0 : mobileSheetOpen ? 1 : searchOpen ? 2 : chatOpen ? 3 : -1}
            sx={{ height: 56 }}
          >
            <BottomNavigationAction
              label="Pages"
              icon={<ViewSidebarOutlinedIcon />}
              data-testid="mobile-thumbnails-btn"
              onClick={() => setMobileThumbnailsOpen(true)}
              sx={{ minWidth: 44, minHeight: 44 }}
            />
            <BottomNavigationAction
              label="Tools"
              icon={<TuneOutlinedIcon />}
              data-testid="mobile-tools-btn"
              onClick={() => setMobileSheetOpen(true)}
              sx={{ minWidth: 44, minHeight: 44 }}
            />
            <BottomNavigationAction
              label="Search"
              icon={<SearchOutlinedIcon />}
              data-testid="mobile-search-btn"
              onClick={() => setSearchOpen(!searchOpen)}
              sx={{ minWidth: 44, minHeight: 44 }}
            />
            <BottomNavigationAction
              label="Chat"
              icon={<SmartToyOutlinedIcon />}
              data-testid="mobile-chat-btn"
              onClick={() => setChatOpen(true)}
              sx={{ minWidth: 44, minHeight: 44 }}
            />
          </BottomNavigation>
        </Paper>
      )}

      <FooterNotice />

      <Suspense fallback={null}>
        <CommandPalette
          onAddBlankPage={() =>
            handleEditOperation(
              'add_blank',
              { index: currentVersion.page_count },
              'Added blank page',
            )
          }
          onDownload={handleDownload}
        />
        <ChatPanel
          fileId={currentVersion.file_id}
          pageCount={currentVersion.page_count}
          selectedPage={selectedPage}
          onJumpToPage={handleJumpToPage}
          onExecuteToolProposal={handleExecuteToolProposal}
        />
      </Suspense>
    </Box>
  );
}
