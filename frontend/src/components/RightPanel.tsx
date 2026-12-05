import { Suspense, lazy, useRef, useState } from 'react';
import {
  Alert,
  Badge,
  Box,
  Button,
  Chip,
  Divider,
  Drawer,
  IconButton,
  InputAdornment,
  List,
  ListItemButton,
  ListItemText,
  Paper,
  Skeleton,
  Slider,
  Stack,
  Tab,
  Tabs,
  TextField,
  Typography,
  useMediaQuery,
  useTheme,
} from '@mui/material';
import CloseIcon from '@mui/icons-material/Close';
import SearchIcon from '@mui/icons-material/Search';
import NavigateBeforeIcon from '@mui/icons-material/NavigateBefore';
import NavigateNextIcon from '@mui/icons-material/NavigateNext';
import AddBoxOutlinedIcon from '@mui/icons-material/AddBoxOutlined';
import ContentCopyOutlinedIcon from '@mui/icons-material/ContentCopyOutlined';
import DeleteOutlineIcon from '@mui/icons-material/DeleteOutline';
import RotateLeftIcon from '@mui/icons-material/RotateLeft';
import RotateRightIcon from '@mui/icons-material/RotateRight';
import CropIcon from '@mui/icons-material/Crop';
import CallMergeIcon from '@mui/icons-material/CallMerge';
import CallSplitIcon from '@mui/icons-material/CallSplit';
import PostAddIcon from '@mui/icons-material/PostAdd';
import ArrowUpwardIcon from '@mui/icons-material/ArrowUpward';
import ArrowDownwardIcon from '@mui/icons-material/ArrowDownward';
import ConstructionOutlinedIcon from '@mui/icons-material/ConstructionOutlined';
import { useEditorStore } from '../store/useEditorStore';
import {
  TOOL_TABS,
  type FileVersion,
  type OptimizeStats,
  type PageSearchResult,
  type TextBlockItem,
  type ToolTabId,
} from '../types';
const ImagesTabPanel = lazy(() =>
  import('./ImagesTabPanel').then((m) => ({ default: m.ImagesTabPanel })),
);
const TextTabPanel = lazy(() =>
  import('./TextTabPanel').then((m) => ({ default: m.TextTabPanel })),
);
const AnnotateTabPanel = lazy(() =>
  import('./AnnotateTabPanel').then((m) => ({ default: m.AnnotateTabPanel })),
);
const PagesExtrasSection = lazy(() =>
  import('./PagesExtrasSection').then((m) => ({ default: m.PagesExtrasSection })),
);
const FormsTabPanel = lazy(() =>
  import('./FormsTabPanel').then((m) => ({ default: m.FormsTabPanel })),
);
const LinksTabPanel = lazy(() =>
  import('./LinksTabPanel').then((m) => ({ default: m.LinksTabPanel })),
);
const SecurityTabPanel = lazy(() =>
  import('./SecurityTabPanel').then((m) => ({ default: m.SecurityTabPanel })),
);
const OptimizeTabPanel = lazy(() =>
  import('./OptimizeTabPanel').then((m) => ({ default: m.OptimizeTabPanel })),
);
const OcrTabPanel = lazy(() =>
  import('./OcrTabPanel').then((m) => ({ default: m.OcrTabPanel })),
);
const TranslateTabPanel = lazy(() =>
  import('./TranslateTabPanel').then((m) => ({ default: m.TranslateTabPanel })),
);
const MoreTabPanel = lazy(() =>
  import('./MoreTabPanel').then((m) => ({ default: m.MoreTabPanel })),
);

function TabFallback() {
  return (
    <Stack spacing={1.5}>
      <Skeleton variant="rounded" height={42} />
      <Skeleton variant="rounded" height={120} />
      <Skeleton variant="rounded" height={90} />
    </Stack>
  );
}

interface RightPanelProps {
  fileId: string;
  pageCount: number;
  sizeBytes: number;
  isScannedHint: boolean;
  isEncrypted: boolean;
  formsCount: number;
  optimizeStats?: OptimizeStats;
  searchResults: PageSearchResult[];
  totalSearchMatches: number;
  textBlocks: TextBlockItem[];
  textBlocksLoading?: boolean;
  onJumpToPage: (page: number) => void;
  onEditOperation: (op: string, payload: Record<string, unknown>, label: string) => Promise<void>;
  onPushExternalVersion: (version: FileVersion) => void;
  onOpenConvertedPdf: (version: FileVersion, fileName: string) => void;
  onUploadSecondaryAndRun: (
    file: File,
    mode: 'merge' | 'insert',
    options?: { atPage?: number; sourceRange?: string },
  ) => Promise<void>;
  onReorderPage: (fromPage: number, toPage: number) => Promise<void>;
}

export function RightPanel({
  fileId,
  pageCount,
  sizeBytes,
  isScannedHint,
  isEncrypted,
  formsCount,
  optimizeStats,
  searchResults,
  totalSearchMatches,
  textBlocks,
  textBlocksLoading = false,
  onJumpToPage,
  onEditOperation,
  onPushExternalVersion,
  onOpenConvertedPdf,
  onUploadSecondaryAndRun,
  onReorderPage,
}: RightPanelProps) {
  const theme = useTheme();
  const isMobile = useMediaQuery(theme.breakpoints.down('md'));
  const mergeInputRef = useRef<HTMLInputElement>(null);
  const insertInputRef = useRef<HTMLInputElement>(null);

  const [splitRange, setSplitRange] = useState('1-2');
  const [insertAtPage, setInsertAtPage] = useState('1');
  const [insertSourcePages, setInsertSourcePages] = useState('');

  const activeTab = useEditorStore((s) => s.activeTab);
  const selectedPage = useEditorStore((s) => s.selectedPage);
  const selectedPages = useEditorStore((s) => s.selectedPages);
  const zoom = useEditorStore((s) => s.zoom);
  const zoomMode = useEditorStore((s) => s.zoomMode);
  const viewRotation = useEditorStore((s) => s.viewRotation);
  const searchQuery = useEditorStore((s) => s.searchQuery);
  const activeMatchGlobalIndex = useEditorStore((s) => s.activeMatchGlobalIndex);
  const cropMode = useEditorStore((s) => s.cropMode);
  const cropBox = useEditorStore((s) => s.cropBox);
  const suggestionDismissed = useEditorStore((s) => s.suggestionDismissed);
  const busyMessage = useEditorStore((s) => s.busyMessage);
  const mobileSheetOpen = useEditorStore((s) => s.mobileSheetOpen);

  const setActiveTab = useEditorStore((s) => s.setActiveTab);
  const setZoom = useEditorStore((s) => s.setZoom);
  const setZoomMode = useEditorStore((s) => s.setZoomMode);
  const rotateView = useEditorStore((s) => s.rotateView);
  const setSearchQuery = useEditorStore((s) => s.setSearchQuery);
  const setActiveMatchGlobalIndex = useEditorStore((s) => s.setActiveMatchGlobalIndex);
  const setCropMode = useEditorStore((s) => s.setCropMode);
  const setCropBox = useEditorStore((s) => s.setCropBox);
  const dismissSuggestion = useEditorStore((s) => s.dismissSuggestion);
  const setMobileSheetOpen = useEditorStore((s) => s.setMobileSheetOpen);

  const activeTabDef = TOOL_TABS.find((t) => t.id === activeTab) ?? TOOL_TABS[0];

  const handleCycleMatch = (delta: number) => {
    if (totalSearchMatches === 0) return;
    const next = (activeMatchGlobalIndex + delta + totalSearchMatches) % totalSearchMatches;
    setActiveMatchGlobalIndex(next);

    let running = 0;
    for (const res of searchResults) {
      if (next < running + res.matches.length) {
        onJumpToPage(res.pageNumber);
        break;
      }
      running += res.matches.length;
    }
  };

  const panelBody = (
    <Box
      data-testid="right-options-panel"
      sx={{
        display: 'flex',
        flexDirection: 'column',
        flex: 1,
        minHeight: 0,
        overflow: 'hidden',
      }}
    >
      {/* Tool Tabs */}
      <Tabs
        value={activeTab}
        onChange={(_, val: ToolTabId) => setActiveTab(val)}
        variant="scrollable"
        scrollButtons="auto"
        aria-label="Editor tool tabs"
        sx={{
          borderBottom: 1,
          borderColor: 'divider',
          minHeight: 42,
          '& .MuiTab-root': {
            minHeight: 42,
            minWidth: 68,
            px: 1.5,
            fontSize: '0.8rem',
            textTransform: 'none',
          },
        }}
      >
        {TOOL_TABS.map((tab) => (
          <Tab
            key={tab.id}
            value={tab.id}
            label={
              tab.id === 'forms' && formsCount > 0 ? (
                <Badge
                  badgeContent={formsCount}
                  color="primary"
                  data-testid="forms-tab-badge"
                  sx={{ '& .MuiBadge-badge': { right: -10, top: 2 } }}
                >
                  {tab.label}
                </Badge>
              ) : (
                tab.label
              )
            }
            data-testid={`tab-${tab.id}`}
          />
        ))}
      </Tabs>

      <Box sx={{ flex: 1, overflowY: 'auto', p: 2 }}>
        {/* Contextual Suggestions */}
        {isScannedHint && !suggestionDismissed && (
          <Alert
            severity="info"
            onClose={dismissSuggestion}
            data-testid="contextual-suggestion"
            action={
              <Button
                color="inherit"
                size="small"
                data-testid="run-ocr-suggestion-btn"
                onClick={() => setActiveTab('ocr')}
              >
                Run OCR?
              </Button>
            }
            sx={{ mb: 1.5, fontSize: '0.8rem' }}
          >
            Scanned PDF detected — Run OCR?
          </Alert>
        )}

        {sizeBytes >= 2 * 1024 * 1024 && !suggestionDismissed && (
          <Alert
            severity="info"
            data-testid="compress-suggestion"
            action={
              <Button
                color="inherit"
                size="small"
                data-testid="compress-suggestion-btn"
                onClick={() => setActiveTab('optimize')}
              >
                Compress?
              </Button>
            }
            sx={{ mb: 1.5, fontSize: '0.8rem' }}
          >
            Large file ({(sizeBytes / (1024 * 1024)).toFixed(1)} MB) — Compress?
          </Alert>
        )}

        {/* VIEW TAB */}
        {activeTab === 'view' && (
          <Stack spacing={2.25} data-testid="view-tab-content">
            <Box>
              <Typography variant="subtitle2" fontWeight={700} gutterBottom>
                Zoom &amp; Fit
              </Typography>
              <Stack direction="row" spacing={1} sx={{ mb: 1.5 }}>
                <Button
                  size="small"
                  variant={zoomMode === 'fit-width' ? 'contained' : 'outlined'}
                  onClick={() => setZoomMode('fit-width')}
                  fullWidth
                >
                  Fit Width
                </Button>
                <Button
                  size="small"
                  variant={zoomMode === 'fit-page' ? 'contained' : 'outlined'}
                  onClick={() => setZoomMode('fit-page')}
                  fullWidth
                >
                  Fit Page
                </Button>
              </Stack>
              <Slider
                aria-label="Zoom level"
                min={0.35}
                max={3}
                step={0.05}
                value={zoomMode === 'custom' ? zoom : 1}
                onChange={(_, val) => setZoom(val as number)}
              />
            </Box>

            <Divider />

            <Box>
              <Typography variant="subtitle2" fontWeight={700} gutterBottom>
                Rotate View ({viewRotation}°)
              </Typography>
              <Stack direction="row" spacing={1}>
                <Button
                  size="small"
                  variant="outlined"
                  startIcon={<RotateLeftIcon />}
                  onClick={() => rotateView(-90)}
                  fullWidth
                >
                  View Left
                </Button>
                <Button
                  size="small"
                  variant="outlined"
                  startIcon={<RotateRightIcon />}
                  onClick={() => rotateView(90)}
                  fullWidth
                >
                  View Right
                </Button>
              </Stack>
            </Box>

            <Divider />

            <Box>
              <Typography variant="subtitle2" fontWeight={700} gutterBottom>
                Search Text
              </Typography>
              <TextField
                size="small"
                fullWidth
                placeholder="Find text across pages..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                inputProps={{ 'data-testid': 'search-input', 'aria-label': 'Search text' }}
                InputProps={{
                  startAdornment: (
                    <InputAdornment position="start">
                      <SearchIcon fontSize="small" />
                    </InputAdornment>
                  ),
                  endAdornment: searchQuery ? (
                    <InputAdornment position="end">
                      <IconButton
                        size="small"
                        aria-label="Clear search"
                        onClick={() => setSearchQuery('')}
                      >
                        <CloseIcon fontSize="small" />
                      </IconButton>
                    </InputAdornment>
                  ) : null,
                }}
              />

              {searchQuery.trim() && (
                <Box sx={{ mt: 1.5 }}>
                  <Stack
                    direction="row"
                    alignItems="center"
                    justifyContent="space-between"
                    sx={{ mb: 1 }}
                  >
                    <Typography variant="caption" color="text.secondary" data-testid="search-summary">
                      {totalSearchMatches === 0
                        ? 'No matches found'
                        : `${activeMatchGlobalIndex + 1} of ${totalSearchMatches} matches`}
                    </Typography>
                    <Stack direction="row" spacing={0.5}>
                      <IconButton
                        size="small"
                        aria-label="Previous match"
                        disabled={totalSearchMatches === 0}
                        onClick={() => handleCycleMatch(-1)}
                      >
                        <NavigateBeforeIcon fontSize="small" />
                      </IconButton>
                      <IconButton
                        size="small"
                        aria-label="Next match"
                        disabled={totalSearchMatches === 0}
                        onClick={() => handleCycleMatch(1)}
                      >
                        <NavigateNextIcon fontSize="small" />
                      </IconButton>
                    </Stack>
                  </Stack>

                  {searchResults.length > 0 && (
                    <Paper variant="outlined" sx={{ maxHeight: 220, overflowY: 'auto' }}>
                      <List dense disablePadding data-testid="search-results-list">
                        {searchResults.map((res) => (
                          <ListItemButton
                            key={res.pageNumber}
                            data-testid={`search-result-page-${res.pageNumber}`}
                            onClick={() => onJumpToPage(res.pageNumber)}
                          >
                            <ListItemText
                              primary={`Page ${res.pageNumber}`}
                              secondary={`${res.matches.length} match${res.matches.length === 1 ? '' : 'es'}`}
                            />
                          </ListItemButton>
                        ))}
                      </List>
                    </Paper>
                  )}
                </Box>
              )}
            </Box>
          </Stack>
        )}

        {/* PAGES TAB */}
        {activeTab === 'pages' && (
          <Stack spacing={2} data-testid="pages-tab-content">
            <Stack direction="row" alignItems="center" justifyContent="space-between">
              <Typography variant="subtitle2" fontWeight={700}>
                Page Operations
              </Typography>
              <Chip
                size="small"
                color="primary"
                variant="outlined"
                label={`Selected: ${selectedPages.join(', ')}`}
                data-testid="selected-pages-chip"
              />
            </Stack>

            <Stack direction="row" spacing={1}>
              <Button
                size="small"
                variant="outlined"
                startIcon={<AddBoxOutlinedIcon />}
                disabled={Boolean(busyMessage)}
                data-testid="add-blank-page-btn"
                onClick={() =>
                  onEditOperation('add_blank', { index: selectedPage }, 'Added blank page')
                }
                fullWidth
              >
                Add Blank
              </Button>
              <Button
                size="small"
                variant="outlined"
                startIcon={<ContentCopyOutlinedIcon />}
                disabled={Boolean(busyMessage)}
                data-testid="duplicate-page-btn"
                onClick={() =>
                  onEditOperation('duplicate', { page: selectedPage }, `Duplicated page ${selectedPage}`)
                }
                fullWidth
              >
                Duplicate
              </Button>
            </Stack>

            <Stack direction="row" spacing={1}>
              <Button
                size="small"
                variant="outlined"
                color="error"
                startIcon={<DeleteOutlineIcon />}
                disabled={Boolean(busyMessage) || pageCount <= selectedPages.length}
                data-testid="delete-page-btn"
                onClick={() =>
                  onEditOperation('delete', { pages: selectedPages }, 'Deleted selected page(s)')
                }
                fullWidth
              >
                Delete
              </Button>
              <Button
                size="small"
                variant="outlined"
                startIcon={<ArrowUpwardIcon />}
                disabled={Boolean(busyMessage) || selectedPage <= 1}
                data-testid="panel-move-up-btn"
                onClick={() => onReorderPage(selectedPage, selectedPage - 1)}
                fullWidth
              >
                Move Up
              </Button>
              <Button
                size="small"
                variant="outlined"
                startIcon={<ArrowDownwardIcon />}
                disabled={Boolean(busyMessage) || selectedPage >= pageCount}
                data-testid="panel-move-down-btn"
                onClick={() => onReorderPage(selectedPage, selectedPage + 1)}
                fullWidth
              >
                Move Down
              </Button>
            </Stack>

            <Divider />

            <Box>
              <Typography variant="subtitle2" fontWeight={700} gutterBottom>
                Rotate Selected Page(s)
              </Typography>
              <Stack direction="row" spacing={1}>
                <Button
                  size="small"
                  variant="outlined"
                  startIcon={<RotateLeftIcon />}
                  disabled={Boolean(busyMessage)}
                  data-testid="rotate-page-ccw-btn"
                  onClick={() =>
                    onEditOperation('rotate', { pages: selectedPages, angle: -90 }, 'Rotated -90°')
                  }
                  fullWidth
                >
                  -90°
                </Button>
                <Button
                  size="small"
                  variant="outlined"
                  startIcon={<RotateRightIcon />}
                  disabled={Boolean(busyMessage)}
                  data-testid="rotate-page-cw-btn"
                  onClick={() =>
                    onEditOperation('rotate', { pages: selectedPages, angle: 90 }, 'Rotated +90°')
                  }
                  fullWidth
                >
                  +90°
                </Button>
                <Button
                  size="small"
                  variant="outlined"
                  disabled={Boolean(busyMessage)}
                  data-testid="rotate-page-180-btn"
                  onClick={() =>
                    onEditOperation('rotate', { pages: selectedPages, angle: 180 }, 'Rotated 180°')
                  }
                  fullWidth
                >
                  180°
                </Button>
              </Stack>
            </Box>

            <Divider />

            <Box>
              <Stack direction="row" alignItems="center" justifyContent="space-between" sx={{ mb: 1 }}>
                <Typography variant="subtitle2" fontWeight={700}>
                  Crop Page
                </Typography>
                <Button
                  size="small"
                  variant={cropMode ? 'contained' : 'outlined'}
                  startIcon={<CropIcon />}
                  data-testid="toggle-crop-btn"
                  onClick={() => setCropMode(!cropMode)}
                >
                  {cropMode ? 'Hide Overlay' : 'Preview Crop'}
                </Button>
              </Stack>
              <Stack direction="row" spacing={1} sx={{ mb: 1 }}>
                <TextField
                  size="small"
                  label="Left %"
                  type="number"
                  value={Math.round(cropBox.x * 100)}
                  onChange={(e) => {
                    const x = Math.min(0.8, Math.max(0, Number(e.target.value) / 100));
                    setCropBox({ ...cropBox, x, width: Math.min(cropBox.width, 1 - x) });
                  }}
                />
                <TextField
                  size="small"
                  label="Top %"
                  type="number"
                  value={Math.round(cropBox.y * 100)}
                  onChange={(e) => {
                    const y = Math.min(0.8, Math.max(0, Number(e.target.value) / 100));
                    setCropBox({ ...cropBox, y, height: Math.min(cropBox.height, 1 - y) });
                  }}
                />
              </Stack>
              <Stack direction="row" spacing={1} sx={{ mb: 1 }}>
                <TextField
                  size="small"
                  label="Width %"
                  type="number"
                  value={Math.round(cropBox.width * 100)}
                  onChange={(e) => {
                    const w = Math.min(1 - cropBox.x, Math.max(0.1, Number(e.target.value) / 100));
                    setCropBox({ ...cropBox, width: w });
                  }}
                />
                <TextField
                  size="small"
                  label="Height %"
                  type="number"
                  value={Math.round(cropBox.height * 100)}
                  onChange={(e) => {
                    const h = Math.min(1 - cropBox.y, Math.max(0.1, Number(e.target.value) / 100));
                    setCropBox({ ...cropBox, height: h });
                  }}
                />
              </Stack>
              <Button
                size="small"
                variant="contained"
                fullWidth
                disabled={Boolean(busyMessage)}
                data-testid="apply-crop-btn"
                onClick={() =>
                  onEditOperation(
                    'crop',
                    { pages: selectedPages, box: cropBox },
                    `Cropped page(s) ${selectedPages.join(', ')}`,
                  )
                }
              >
                Apply Crop
              </Button>
            </Box>

            <Divider />

            <Box>
              <Typography variant="subtitle2" fontWeight={700} gutterBottom>
                Split by Page Range
              </Typography>
              <Stack direction="row" spacing={1}>
                <TextField
                  size="small"
                  fullWidth
                  placeholder="e.g. 1-2, 4"
                  value={splitRange}
                  onChange={(e) => setSplitRange(e.target.value)}
                  inputProps={{ 'data-testid': 'split-range-input', 'aria-label': 'Split page range' }}
                />
                <Button
                  size="small"
                  variant="outlined"
                  startIcon={<CallSplitIcon />}
                  disabled={Boolean(busyMessage) || !splitRange.trim()}
                  data-testid="split-btn"
                  onClick={() =>
                    onEditOperation('split', { range: splitRange }, `Split pages (${splitRange})`)
                  }
                >
                  Split
                </Button>
              </Stack>
            </Box>

            <Divider />

            <Box>
              <Typography variant="subtitle2" fontWeight={700} gutterBottom>
                Merge &amp; Insert from Another PDF
              </Typography>
              <input
                ref={mergeInputRef}
                type="file"
                accept=".pdf,.xps,.epub,.cbz,.png,.jpg,.jpeg,.webp"
                hidden
                data-testid="merge-file-input"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) onUploadSecondaryAndRun(file, 'merge');
                  e.target.value = '';
                }}
              />
              <Button
                size="small"
                variant="outlined"
                fullWidth
                startIcon={<CallMergeIcon />}
                disabled={Boolean(busyMessage)}
                data-testid="merge-pdf-btn"
                onClick={() => mergeInputRef.current?.click()}
                sx={{ mb: 1.5 }}
              >
                Merge Another PDF (Append)
              </Button>

              <Stack direction="row" spacing={1} sx={{ mb: 1 }}>
                <TextField
                  size="small"
                  label="After Page"
                  type="number"
                  value={insertAtPage}
                  onChange={(e) => setInsertAtPage(e.target.value)}
                  inputProps={{ min: 0, max: pageCount, 'data-testid': 'insert-at-input' }}
                />
                <TextField
                  size="small"
                  label="Pages (opt.)"
                  placeholder="e.g. 1,2"
                  value={insertSourcePages}
                  onChange={(e) => setInsertSourcePages(e.target.value)}
                  inputProps={{ 'data-testid': 'insert-source-pages-input' }}
                />
              </Stack>
              <input
                ref={insertInputRef}
                type="file"
                accept=".pdf,.xps,.epub,.cbz,.png,.jpg,.jpeg,.webp"
                hidden
                data-testid="insert-file-input"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) {
                    const parsedAt = Math.min(pageCount, Math.max(0, Number(insertAtPage) || 0));
                    onUploadSecondaryAndRun(file, 'insert', {
                      atPage: parsedAt,
                      sourceRange: insertSourcePages,
                    });
                  }
                  e.target.value = '';
                }}
              />
              <Button
                size="small"
                variant="outlined"
                fullWidth
                startIcon={<PostAddIcon />}
                disabled={Boolean(busyMessage)}
                data-testid="insert-pdf-btn"
                onClick={() => insertInputRef.current?.click()}
              >
                Insert Pages from PDF
              </Button>
            </Box>

            <Divider />

            <Suspense fallback={<TabFallback />}>
              <PagesExtrasSection fileId={fileId} onEditOperation={onEditOperation} />
            </Suspense>
          </Stack>
        )}

        {/* TEXT TAB */}
        {activeTab === 'text' && (
          <Suspense fallback={<TabFallback />}>
            <TextTabPanel
              fileId={fileId}
              selectedPage={selectedPage}
              textBlocks={textBlocks}
              textBlocksLoading={textBlocksLoading}
              onEditOperation={onEditOperation}
            />
          </Suspense>
        )}

        {/* IMAGES TAB */}
        {activeTab === 'images' && (
          <Suspense fallback={<TabFallback />}>
            <ImagesTabPanel
              fileId={fileId}
              selectedPage={selectedPage}
              onEditOperation={onEditOperation}
            />
          </Suspense>
        )}

        {/* ANNOTATE TAB */}
        {activeTab === 'annotate' && (
          <Suspense fallback={<TabFallback />}>
            <AnnotateTabPanel
              fileId={fileId}
              selectedPage={selectedPage}
              onEditOperation={onEditOperation}
            />
          </Suspense>
        )}

        {/* FORMS TAB */}
        {activeTab === 'forms' && (
          <Suspense fallback={<TabFallback />}>
            <FormsTabPanel
              fileId={fileId}
              selectedPage={selectedPage}
              onEditOperation={onEditOperation}
            />
          </Suspense>
        )}

        {/* LINKS & BOOKMARKS TAB */}
        {activeTab === 'links' && (
          <Suspense fallback={<TabFallback />}>
            <LinksTabPanel
              fileId={fileId}
              selectedPage={selectedPage}
              pageCount={pageCount}
              onJumpToPage={onJumpToPage}
              onEditOperation={onEditOperation}
            />
          </Suspense>
        )}

        {/* SECURITY TAB */}
        {activeTab === 'security' && (
          <Suspense fallback={<TabFallback />}>
            <SecurityTabPanel
              fileId={fileId}
              isEncrypted={isEncrypted}
              onEditOperation={onEditOperation}
            />
          </Suspense>
        )}

        {/* OPTIMIZE TAB */}
        {activeTab === 'optimize' && (
          <Suspense fallback={<TabFallback />}>
            <OptimizeTabPanel
              currentSizeBytes={sizeBytes}
              lastStats={optimizeStats}
              onEditOperation={onEditOperation}
            />
          </Suspense>
        )}

        {/* OCR TAB */}
        {activeTab === 'ocr' && (
          <Suspense fallback={<TabFallback />}>
            <OcrTabPanel
              fileId={fileId}
              pageCount={pageCount}
              onOcrPdfReady={onPushExternalVersion}
            />
          </Suspense>
        )}

        {/* TRANSLATE TAB */}
        {activeTab === 'translate' && (
          <Suspense fallback={<TabFallback />}>
            <TranslateTabPanel
              fileId={fileId}
              pageCount={pageCount}
              isScannedHint={isScannedHint}
              textBlocks={textBlocks}
              onTranslatedPdfReady={onPushExternalVersion}
              onJumpToOcr={() => setActiveTab('ocr')}
            />
          </Suspense>
        )}

        {/* MORE TAB */}
        {activeTab === 'more' && (
          <Suspense fallback={<TabFallback />}>
            <MoreTabPanel
              fileId={fileId}
              onEditOperation={onEditOperation}
              onOpenConvertedPdf={onOpenConvertedPdf}
            />
          </Suspense>
        )}

        {/* COMING SOON TABS */}
        {!activeTabDef.active && (
          <Paper
            variant="outlined"
            data-testid={`coming-soon-${activeTabDef.id}`}
            sx={{ p: 3, textAlign: 'center', borderRadius: 2, mt: 2 }}
          >
            <ConstructionOutlinedIcon color="action" sx={{ fontSize: 40, mb: 1 }} />
            <Typography variant="subtitle1" fontWeight={700} gutterBottom>
              {activeTabDef.label} — Coming Soon
            </Typography>
            <Typography variant="body2" color="text.secondary">
              {activeTabDef.description}. This tool is planned for an upcoming phase.
            </Typography>
          </Paper>
        )}
      </Box>
    </Box>
  );

  if (isMobile) {
    return (
      <Drawer
        anchor="bottom"
        open={mobileSheetOpen}
        onClose={() => setMobileSheetOpen(false)}
        PaperProps={{
          sx: {
            height: '72dvh',
            display: 'flex',
            flexDirection: 'column',
            overflow: 'hidden',
            borderTopLeftRadius: 16,
            borderTopRightRadius: 16,
          },
        }}
      >
        <Box
          sx={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            px: 2,
            pt: 1,
          }}
        >
          <Typography variant="subtitle2" fontWeight={700}>
            Tools
          </Typography>
          <IconButton
            size="small"
            aria-label="Close tools sheet"
            data-testid="close-mobile-sheet-btn"
            onClick={() => setMobileSheetOpen(false)}
          >
            <CloseIcon fontSize="small" />
          </IconButton>
        </Box>
        {panelBody}
      </Drawer>
    );
  }

  return (
    <Box
      component="aside"
      aria-label="Tool options panel"
      sx={{
        width: 340,
        flexShrink: 0,
        borderLeft: 1,
        borderColor: 'divider',
        bgcolor: 'background.paper',
        display: 'flex',
        flexDirection: 'column',
      }}
    >
      {panelBody}
    </Box>
  );
}
