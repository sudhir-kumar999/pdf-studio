import { useEffect, useState } from 'react';
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  FormControl,
  FormControlLabel,
  InputLabel,
  List,
  ListItemButton,
  ListItemText,
  MenuItem,
  Paper,
  Select,
  Stack,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableRow,
  TextField,
  Typography,
} from '@mui/material';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import FindReplaceIcon from '@mui/icons-material/FindReplace';
import TouchAppOutlinedIcon from '@mui/icons-material/TouchAppOutlined';
import TextFieldsIcon from '@mui/icons-material/TextFields';
import ContentCopyIcon from '@mui/icons-material/ContentCopy';
import DownloadOutlinedIcon from '@mui/icons-material/DownloadOutlined';
import TableChartOutlinedIcon from '@mui/icons-material/TableChartOutlined';
import {
  ApiError,
  extractText,
  fetchTables,
  getTablesExportUrl,
} from '../api/client';
import { useEditorStore } from '../store/useEditorStore';
import type { PdfTableItem, TextBlockItem, TextExtractFormat } from '../types';
import { resolvePreviewFontFamily, useAvailableFonts } from '../utils/fonts';

interface TextTabPanelProps {
  fileId: string;
  selectedPage: number;
  textBlocks: TextBlockItem[];
  textBlocksLoading?: boolean;
  onEditOperation: (op: string, payload: Record<string, unknown>, label: string) => Promise<void>;
}

const FALLBACK_FONT_OPTIONS = [
  { id: 'noto-sans', label: 'Noto Sans (Default)', css_family: 'PdfNotoSans', rtl: false, sample_text: 'Sample Text', family: 'Noto Sans', category: 'sans', scripts: ['Latin'], available: true, file_url: '/api/fonts/noto-sans/file' },
  { id: 'noto-sans-devanagari', label: 'Noto Sans Devanagari (Hindi)', css_family: 'PdfNotoDevanagari', rtl: false, sample_text: 'नमस्ते', family: 'Noto Sans Devanagari', category: 'indic', scripts: ['Devanagari'], available: true, file_url: '/api/fonts/noto-sans-devanagari/file' },
];

export function TextTabPanel({
  fileId,
  selectedPage,
  textBlocks,
  textBlocksLoading = false,
  onEditOperation,
}: TextTabPanelProps) {
  // Search & Replace state
  const [searchText, setSearchText] = useState('');
  const [replaceText, setReplaceText] = useState('');
  const [caseSensitive, setCaseSensitive] = useState(false);
  const [currentPageOnly, setCurrentPageOnly] = useState(false);

  // Add Textbox state
  const [boxText, setBoxText] = useState('');
  const [boxFont, setBoxFont] = useState('noto-sans');
  const [boxSize, setBoxSize] = useState(14);
  const [boxColor, setBoxColor] = useState('#111827');
  const [boxAlign, setBoxAlign] = useState('left');

  // Block editor state
  const [blockText, setBlockText] = useState('');
  const [blockFont, setBlockFont] = useState('noto-sans');
  const [blockSize, setBlockSize] = useState(12);
  const [blockColor, setBlockColor] = useState('#111827');
  const [blockAlign, setBlockAlign] = useState('left');

  // Extract text state
  const [extractFormat, setExtractFormat] = useState<TextExtractFormat>('plain');
  const [extractedOutput, setExtractedOutput] = useState('');
  const [extractBusy, setExtractBusy] = useState(false);

  // Tables state
  const [tables, setTables] = useState<PdfTableItem[] | null>(null);
  const [tablesBusy, setTablesBusy] = useState(false);

  const clickToEditActive = useEditorStore((s) => s.clickToEditActive);
  const inPlaceEditActive = useEditorStore((s) => s.inPlaceEditActive);
  const selectedTextBlock = useEditorStore((s) => s.selectedTextBlock);
  const selectedBlockTargetBox = useEditorStore((s) => s.selectedBlockTargetBox);
  const textboxPlacementMode = useEditorStore((s) => s.textboxPlacementMode);
  const textboxBox = useEditorStore((s) => s.textboxBox);
  const busyMessage = useEditorStore((s) => s.busyMessage);

  const setClickToEditActive = useEditorStore((s) => s.setClickToEditActive);
  const setInPlaceEditActive = useEditorStore((s) => s.setInPlaceEditActive);
  const setSelectedTextBlock = useEditorStore((s) => s.setSelectedTextBlock);
  const setSelectedBlockTargetBox = useEditorStore((s) => s.setSelectedBlockTargetBox);
  const setSelectedBlockPreview = useEditorStore((s) => s.setSelectedBlockPreview);
  const setTextboxPlacementMode = useEditorStore((s) => s.setTextboxPlacementMode);
  const setTextboxBox = useEditorStore((s) => s.setTextboxBox);
  const setTextboxDraft = useEditorStore((s) => s.setTextboxDraft);
  const setMobileSheetOpen = useEditorStore((s) => s.setMobileSheetOpen);
  const showToast = useEditorStore((s) => s.showToast);

  const { fonts: bundledFonts } = useAvailableFonts();
  const fontOptions = bundledFonts.length > 0 ? bundledFonts : FALLBACK_FONT_OPTIONS;

  useEffect(() => {
    if (selectedTextBlock) {
      setBlockText(selectedTextBlock.text);
      const low = selectedTextBlock.font.toLowerCase();
      if (low.includes('devanagari')) setBlockFont('noto-sans-devanagari');
      else if (low.includes('arabic')) setBlockFont('noto-sans-arabic');
      else if (low.includes('noto') && low.includes('serif')) setBlockFont('noto-serif');
      else if (low.includes('noto') && low.includes('mono')) setBlockFont('noto-sans-mono');
      else if (low.includes('noto') && low.includes('bold')) setBlockFont('noto-sans-bold');
      else if (!low.includes('noto') && (low.includes('helv') || low.includes('arial') || low.includes('calibri')) && low.includes('bold')) setBlockFont('hebo');
      else if (!low.includes('noto') && (low.includes('helv') || low.includes('arial') || low.includes('calibri'))) setBlockFont('helv');
      else if (!low.includes('noto') && (low.includes('times') || low.includes('tiro'))) setBlockFont('times');
      else if (!low.includes('noto') && (low.includes('cour') || low.includes('courier'))) setBlockFont('cour');
      else if (low.includes('serif')) setBlockFont('noto-serif');
      else if (low.includes('mono')) setBlockFont('noto-sans-mono');
      else setBlockFont('noto-sans');
      setBlockSize(Math.max(6, Number((selectedTextBlock.size || 12).toFixed(1))));
      setBlockColor(selectedTextBlock.color || '#111827');
      setBlockAlign(selectedTextBlock.align || 'left');
    }
  }, [selectedTextBlock]);

  useEffect(() => {
    setExtractedOutput('');
    setTables(null);
  }, [fileId]);

  useEffect(() => {
    if (!selectedTextBlock) {
      setSelectedBlockPreview(null);
      return;
    }
    setSelectedBlockPreview({
      text: blockText,
      font: blockFont,
      fontFamily: resolvePreviewFontFamily(blockFont, fontOptions),
      size: blockSize,
      color: blockColor,
      align: blockAlign,
      rtl: Boolean(fontOptions.find((f) => f.id === blockFont)?.rtl),
    });
  }, [
    selectedTextBlock,
    blockText,
    blockFont,
    blockSize,
    blockColor,
    blockAlign,
    fontOptions,
    setSelectedBlockPreview,
  ]);

  useEffect(() => {
    setTextboxDraft({
      text: boxText,
      font: boxFont,
      fontFamily: resolvePreviewFontFamily(boxFont, fontOptions),
      size: boxSize,
      color: boxColor,
      align: boxAlign,
      rtl: Boolean(fontOptions.find((f) => f.id === boxFont)?.rtl),
    });
  }, [boxText, boxFont, boxSize, boxColor, boxAlign, fontOptions, setTextboxDraft]);

  const blockMoved = Boolean(
    selectedTextBlock &&
      selectedBlockTargetBox &&
      (Math.abs(selectedBlockTargetBox.x - selectedTextBlock.bbox.x) > 0.002 ||
        Math.abs(selectedBlockTargetBox.y - selectedTextBlock.bbox.y) > 0.002 ||
        Math.abs(selectedBlockTargetBox.width - selectedTextBlock.bbox.width) > 0.003 ||
        Math.abs(selectedBlockTargetBox.height - selectedTextBlock.bbox.height) > 0.003),
  );

  const pageBlocks = textBlocks.filter((b) => b.page === selectedPage);

  const handleExtract = async () => {
    try {
      setExtractBusy(true);
      const data = await extractText(fileId, extractFormat);
      const textStr =
        typeof data === 'string' ? data : JSON.stringify(data, null, 2);
      setExtractedOutput(textStr);
    } catch (err) {
      showToast(err instanceof ApiError ? err.message : 'Text extraction failed.', 'error');
    } finally {
      setExtractBusy(false);
    }
  };

  const handleDownloadExtracted = () => {
    if (!extractedOutput) return;
    const extMap: Record<TextExtractFormat, string> = {
      plain: 'txt',
      html: 'html',
      blocks: 'json',
      words: 'json',
      json: 'json',
    };
    const blob = new Blob([extractedOutput], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `extracted.${extMap[extractFormat]}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const handleDetectTables = async () => {
    try {
      setTablesBusy(true);
      const found = await fetchTables(fileId);
      setTables(found);
      if (found.length === 0) {
        showToast('No tables detected in this document.', 'info');
      } else {
        showToast(`Detected ${found.length} table(s).`, 'success');
      }
    } catch (err) {
      showToast(err instanceof ApiError ? err.message : 'Table detection failed.', 'error');
    } finally {
      setTablesBusy(false);
    }
  };

  return (
    <Stack spacing={1} data-testid="text-tab-content">
      {/* 1. Search & Replace */}
      <Accordion defaultExpanded disableGutters variant="outlined">
        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
          <Stack direction="row" spacing={1} alignItems="center">
            <FindReplaceIcon fontSize="small" color="primary" />
            <Typography variant="subtitle2" fontWeight={700}>
              Search &amp; Replace
            </Typography>
          </Stack>
        </AccordionSummary>
        <AccordionDetails>
          <Stack spacing={1.25}>
            <TextField
              size="small"
              label="Find text"
              value={searchText}
              onChange={(e) => setSearchText(e.target.value)}
              inputProps={{ 'data-testid': 'replace-search-input' }}
            />
            <TextField
              size="small"
              label="Replace with"
              value={replaceText}
              onChange={(e) => setReplaceText(e.target.value)}
              inputProps={{ 'data-testid': 'replace-with-input' }}
            />
            <Stack direction="row" justifyContent="space-between">
              <FormControlLabel
                control={
                  <Switch
                    size="small"
                    checked={caseSensitive}
                    onChange={(e) => setCaseSensitive(e.target.checked)}
                  />
                }
                label={<Typography variant="caption">Match case</Typography>}
              />
              <FormControlLabel
                control={
                  <Switch
                    size="small"
                    checked={currentPageOnly}
                    onChange={(e) => setCurrentPageOnly(e.target.checked)}
                  />
                }
                label={<Typography variant="caption">Page {selectedPage} only</Typography>}
              />
            </Stack>
            <Button
              size="small"
              variant="contained"
              disabled={!searchText || Boolean(busyMessage)}
              data-testid="replace-submit-btn"
              onClick={() =>
                onEditOperation(
                  'search_replace',
                  {
                    search_text: searchText,
                    replace_text: replaceText,
                    case_sensitive: caseSensitive,
                    ...(currentPageOnly ? { pages: [selectedPage] } : {}),
                  },
                  `Replaced "${searchText}"`,
                )
              }
            >
              Replace All
            </Button>
          </Stack>
        </AccordionDetails>
      </Accordion>

      {/* Direct In-Place Text Editing (Separate Inline Mode) */}
      <Paper
        variant="outlined"
        sx={{
          p: 1.25,
          borderRadius: 1.5,
          borderColor: inPlaceEditActive ? 'primary.main' : 'divider',
        }}
      >
        <Stack spacing={0.75}>
          <Stack direction="row" spacing={1} alignItems="center" justifyContent="space-between">
            <Typography variant="subtitle2" fontWeight={700} sx={{ display: 'flex', alignItems: 'center', gap: 0.75 }}>
              <TextFieldsIcon fontSize="small" color="primary" />
              Direct In-Place Edit
            </Typography>
            <Chip size="small" label="Inline" color={inPlaceEditActive ? 'primary' : 'default'} variant="outlined" />
          </Stack>
          <Typography variant="caption" color="text.secondary">
            Click any text on the PDF page to type directly in place with auto-matched font, size &amp; color.
          </Typography>
          <Button
            size="small"
            variant={inPlaceEditActive ? 'contained' : 'outlined'}
            color="primary"
            startIcon={<TextFieldsIcon />}
            data-testid="toggle-in-place-edit-btn"
            onClick={() => setInPlaceEditActive(!inPlaceEditActive)}
          >
            {inPlaceEditActive ? 'In-Place Edit Active (Click Any Page Text)' : 'Enable Direct In-Place Edit'}
          </Button>
        </Stack>
      </Paper>

      {/* 2. Click-to-Edit Existing Block */}
      <Accordion defaultExpanded disableGutters variant="outlined">
        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
          <Stack direction="row" spacing={1} alignItems="center">
            <TouchAppOutlinedIcon fontSize="small" color="primary" />
            <Typography variant="subtitle2" fontWeight={700}>
              Click-to-Edit Block
            </Typography>
          </Stack>
        </AccordionSummary>
        <AccordionDetails>
          <Stack spacing={1.25}>
            <Button
              size="small"
              variant={clickToEditActive ? 'contained' : 'outlined'}
              startIcon={<TouchAppOutlinedIcon />}
              data-testid="toggle-click-to-edit-btn"
              onClick={() => setClickToEditActive(!clickToEditActive)}
            >
              {clickToEditActive ? 'Click-to-Edit Active (Click Page Text)' : 'Enable Click-to-Edit'}
            </Button>

            {clickToEditActive && textBlocksLoading && pageBlocks.length === 0 && (
              <Stack direction="row" spacing={1} alignItems="center">
                <CircularProgress size={16} />
                <Typography variant="caption" color="text.secondary">
                  Detecting editable text blocks...
                </Typography>
              </Stack>
            )}

            {clickToEditActive && !textBlocksLoading && pageBlocks.length === 0 && !selectedTextBlock && (
              <Alert severity="info" sx={{ fontSize: '0.78rem' }}>
                No text blocks detected on Page {selectedPage}. You can still use Add Textbox below or run OCR.
              </Alert>
            )}

            {clickToEditActive && pageBlocks.length > 0 && !selectedTextBlock && (
              <Paper variant="outlined" sx={{ maxHeight: 150, overflowY: 'auto' }}>
                <List dense disablePadding data-testid="text-blocks-list">
                  {pageBlocks.map((blk) => (
                    <ListItemButton
                      key={blk.block_id}
                      data-testid={`panel-block-${blk.block_id}`}
                      onClick={() => setSelectedTextBlock(blk)}
                    >
                      <ListItemText
                        primary={blk.text}
                        primaryTypographyProps={{ noWrap: true, fontSize: '0.8rem' }}
                        secondary={`${blk.size}pt`}
                      />
                    </ListItemButton>
                  ))}
                </List>
              </Paper>
            )}

            {selectedTextBlock && (
              <Stack spacing={1} data-testid="block-editor-form">
                <Chip
                  size="small"
                  label={`Editing block on Page ${selectedTextBlock.page}`}
                  onDelete={() => setSelectedTextBlock(null)}
                />
                <TextField
                  size="small"
                  multiline
                  minRows={2}
                  label="Block text"
                  value={blockText}
                  onChange={(e) => setBlockText(e.target.value)}
                  inputProps={{ 'data-testid': 'block-edit-textarea' }}
                />
                <FormControl size="small" fullWidth>
                  <InputLabel>Font</InputLabel>
                  <Select
                    label="Font"
                    value={blockFont}
                    onChange={(e) => setBlockFont(e.target.value)}
                    data-testid="block-font-select"
                  >
                    {fontOptions.map((opt) => (
                      <MenuItem key={opt.id} value={opt.id}>
                        {opt.label}
                      </MenuItem>
                    ))}
                    <MenuItem value="helv">Helvetica</MenuItem>
                    <MenuItem value="hebo">Helvetica Bold</MenuItem>
                    <MenuItem value="times">Times</MenuItem>
                    <MenuItem value="cour">Courier</MenuItem>
                  </Select>
                </FormControl>
                <Paper
                  variant="outlined"
                  data-testid="block-font-live-preview"
                  sx={{
                    p: 1,
                    bgcolor: 'background.default',
                    fontFamily: resolvePreviewFontFamily(blockFont, fontOptions),
                    fontSize: `${Math.min(20, Math.max(11, blockSize))}px`,
                    color: blockColor,
                    textAlign: blockAlign as 'left' | 'center' | 'right',
                    direction: fontOptions.find((f) => f.id === blockFont)?.rtl ? 'rtl' : 'ltr',
                    whiteSpace: 'pre-wrap',
                    wordBreak: 'break-word',
                  }}
                >
                  {blockText || fontOptions.find((f) => f.id === blockFont)?.sample_text || 'Font preview'}
                </Paper>
                <Stack direction="row" spacing={1}>
                  <TextField
                    size="small"
                    type="number"
                    label="Size"
                    value={blockSize}
                    onChange={(e) => setBlockSize(Number(e.target.value) || 12)}
                    inputProps={{ min: 6, max: 72, step: 0.5 }}
                    sx={{ width: 85 }}
                  />
                  <TextField
                    size="small"
                    type="color"
                    label="Color"
                    value={blockColor}
                    onChange={(e) => setBlockColor(e.target.value)}
                    sx={{ width: 75 }}
                  />
                  <FormControl size="small" fullWidth>
                    <InputLabel>Align</InputLabel>
                    <Select
                      label="Align"
                      value={blockAlign}
                      onChange={(e) => setBlockAlign(e.target.value)}
                    >
                      <MenuItem value="left">Left</MenuItem>
                      <MenuItem value="center">Center</MenuItem>
                      <MenuItem value="right">Right</MenuItem>
                    </Select>
                  </FormControl>
                </Stack>
                <Typography variant="caption" color="text.secondary">
                  Tip: Drag the blue box directly on the PDF page to move or resize it in real time.
                </Typography>
                {blockMoved && (
                  <Button
                    size="small"
                    variant="text"
                    data-testid="reset-block-position-btn"
                    onClick={() => setSelectedBlockTargetBox({ ...selectedTextBlock.bbox })}
                  >
                    Reset Position ({Math.round((selectedBlockTargetBox?.x ?? 0) * 100)}%,{' '}
                    {Math.round((selectedBlockTargetBox?.y ?? 0) * 100)}%)
                  </Button>
                )}
                <Button
                  size="small"
                  variant="contained"
                  disabled={Boolean(busyMessage)}
                  data-testid="save-text-block-btn"
                  onClick={() =>
                    onEditOperation(
                      'edit_text_block',
                      {
                        page: selectedTextBlock.page,
                        box: selectedTextBlock.bbox,
                        ...(blockMoved && selectedBlockTargetBox
                          ? { target_box: selectedBlockTargetBox }
                          : {}),
                        new_text: blockText,
                        font: blockFont,
                        size: blockSize,
                        color: blockColor,
                        align: blockAlign,
                      },
                      blockMoved ? 'Moved and updated text block' : 'Updated text block',
                    )
                  }
                >
                  {blockMoved ? 'Save & Move Block' : 'Save Block'}
                </Button>
              </Stack>
            )}
          </Stack>
        </AccordionDetails>
      </Accordion>

      {/* 3. Add Textbox */}
      <Accordion disableGutters variant="outlined">
        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
          <Stack direction="row" spacing={1} alignItems="center">
            <TextFieldsIcon fontSize="small" color="primary" />
            <Typography variant="subtitle2" fontWeight={700}>
              Add Textbox (English / Hindi)
            </Typography>
          </Stack>
        </AccordionSummary>
        <AccordionDetails>
          <Stack spacing={1.25}>
            <TextField
              size="small"
              multiline
              minRows={2}
              label="Text (supports हिन्दी / English)"
              value={boxText}
              onChange={(e) => setBoxText(e.target.value)}
              inputProps={{ 'data-testid': 'add-textbox-input' }}
            />
            <FormControl size="small" fullWidth>
              <InputLabel>Font</InputLabel>
              <Select
                label="Font"
                value={boxFont}
                onChange={(e) => setBoxFont(e.target.value)}
                data-testid="textbox-font-select"
              >
                {fontOptions.map((opt) => (
                  <MenuItem key={opt.id} value={opt.id}>
                    {opt.label}
                  </MenuItem>
                ))}
                <MenuItem value="helv">Helvetica</MenuItem>
                <MenuItem value="times">Times</MenuItem>
                <MenuItem value="cour">Courier</MenuItem>
              </Select>
            </FormControl>
            <Paper
              variant="outlined"
              data-testid="textbox-font-live-preview"
              sx={{
                p: 0.75,
                bgcolor: 'background.default',
                fontFamily: resolvePreviewFontFamily(boxFont, fontOptions),
                fontSize: '0.85rem',
                color: boxColor,
                direction: fontOptions.find((f) => f.id === boxFont)?.rtl ? 'rtl' : 'ltr',
              }}
            >
              {boxText.trim() || fontOptions.find((f) => f.id === boxFont)?.sample_text || 'Live font preview'}
            </Paper>

            <Stack direction="row" spacing={1}>
              <TextField
                size="small"
                type="number"
                label="Size"
                value={boxSize}
                onChange={(e) => setBoxSize(Number(e.target.value) || 14)}
                inputProps={{ min: 6, max: 72, 'data-testid': 'textbox-size-input' }}
                sx={{ width: 80 }}
              />
              <TextField
                size="small"
                type="color"
                label="Color"
                value={boxColor}
                onChange={(e) => setBoxColor(e.target.value)}
                inputProps={{ 'data-testid': 'textbox-color-input' }}
                sx={{ width: 75 }}
              />
              <FormControl size="small" fullWidth>
                <InputLabel>Align</InputLabel>
                <Select
                  label="Align"
                  value={boxAlign}
                  onChange={(e) => setBoxAlign(e.target.value)}
                  data-testid="textbox-align-select"
                >
                  <MenuItem value="left">Left</MenuItem>
                  <MenuItem value="center">Center</MenuItem>
                  <MenuItem value="right">Right</MenuItem>
                  <MenuItem value="justify">Justify</MenuItem>
                </Select>
              </FormControl>
            </Stack>

            <Stack direction="row" spacing={1}>
              <TextField
                size="small"
                type="number"
                label="X %"
                value={Math.round(textboxBox.x * 100)}
                onChange={(e) =>
                  setTextboxBox({ ...textboxBox, x: Math.min(0.9, Math.max(0, Number(e.target.value) / 100)) })
                }
              />
              <TextField
                size="small"
                type="number"
                label="Y %"
                value={Math.round(textboxBox.y * 100)}
                onChange={(e) =>
                  setTextboxBox({ ...textboxBox, y: Math.min(0.9, Math.max(0, Number(e.target.value) / 100)) })
                }
              />
            </Stack>

            <Typography variant="caption" color="text.secondary">
              Drag the green box on the PDF page to position your text in real time before adding.
            </Typography>

            <Stack direction="row" spacing={1}>
              <Button
                size="small"
                variant={textboxPlacementMode ? 'contained' : 'outlined'}
                data-testid="textbox-drag-mode-btn"
                onClick={() => {
                  const next = !textboxPlacementMode;
                  setTextboxPlacementMode(next);
                  if (next) setMobileSheetOpen(false);
                }}
                fullWidth
              >
                {textboxPlacementMode ? 'Hide Box' : 'Drag on Page'}
              </Button>
              <Button
                size="small"
                variant="contained"
                disabled={!boxText.trim() || Boolean(busyMessage)}
                data-testid="add-textbox-submit-btn"
                onClick={async () => {
                  const prevIdx = useEditorStore.getState().historyIndex;
                  await onEditOperation(
                    'add_textbox',
                    {
                      page: selectedPage,
                      box: textboxBox,
                      text: boxText,
                      font: boxFont,
                      size: boxSize,
                      color: boxColor,
                      align: boxAlign,
                    },
                    `Added textbox to page ${selectedPage}`,
                  );
                  if (useEditorStore.getState().historyIndex !== prevIdx) {
                    setBoxText('');
                  }
                }}
                fullWidth
              >
                Add Textbox
              </Button>
            </Stack>
          </Stack>
        </AccordionDetails>
      </Accordion>

      {/* 4. Extract Text */}
      <Accordion disableGutters variant="outlined">
        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
          <Typography variant="subtitle2" fontWeight={700}>
            Extract Text
          </Typography>
        </AccordionSummary>
        <AccordionDetails>
          <Stack spacing={1.25}>
            <Stack direction="row" spacing={1}>
              <FormControl size="small" fullWidth>
                <InputLabel>Format</InputLabel>
                <Select
                  label="Format"
                  value={extractFormat}
                  onChange={(e) => setExtractFormat(e.target.value as TextExtractFormat)}
                  data-testid="extract-format-select"
                >
                  <MenuItem value="plain">Plain Text</MenuItem>
                  <MenuItem value="blocks">Blocks (JSON)</MenuItem>
                  <MenuItem value="words">Words (JSON)</MenuItem>
                  <MenuItem value="html">HTML</MenuItem>
                  <MenuItem value="json">Full JSON</MenuItem>
                </Select>
              </FormControl>
              <Button
                size="small"
                variant="contained"
                disabled={extractBusy}
                data-testid="extract-text-btn"
                onClick={handleExtract}
              >
                Extract
              </Button>
            </Stack>

            {extractedOutput && (
              <>
                <TextField
                  size="small"
                  multiline
                  minRows={4}
                  maxRows={8}
                  value={extractedOutput}
                  InputProps={{ readOnly: true }}
                  inputProps={{ 'data-testid': 'extracted-text-output' }}
                />
                <Stack direction="row" spacing={1}>
                  <Button
                    size="small"
                    variant="outlined"
                    startIcon={<ContentCopyIcon />}
                    onClick={() => {
                      navigator.clipboard?.writeText(extractedOutput);
                      showToast('Copied extracted text to clipboard', 'info');
                    }}
                    fullWidth
                  >
                    Copy
                  </Button>
                  <Button
                    size="small"
                    variant="outlined"
                    startIcon={<DownloadOutlinedIcon />}
                    onClick={handleDownloadExtracted}
                    fullWidth
                  >
                    Save File
                  </Button>
                </Stack>
              </>
            )}
          </Stack>
        </AccordionDetails>
      </Accordion>

      {/* 5. Tables (find_tables) */}
      <Accordion disableGutters variant="outlined">
        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
          <Stack direction="row" spacing={1} alignItems="center">
            <TableChartOutlinedIcon fontSize="small" color="primary" />
            <Typography variant="subtitle2" fontWeight={700}>
              Tables &amp; Export
            </Typography>
          </Stack>
        </AccordionSummary>
        <AccordionDetails>
          <Stack spacing={1.25}>
            <Button
              size="small"
              variant="outlined"
              disabled={tablesBusy}
              data-testid="detect-tables-btn"
              onClick={handleDetectTables}
            >
              Detect Tables
            </Button>

            {tables && tables.length > 0 && (
              <>
                <Typography variant="caption" color="text.secondary" data-testid="tables-found-summary">
                  Found {tables.length} table(s). Preview of Table 1 (Page {tables[0].page}):
                </Typography>
                <Box sx={{ maxHeight: 160, overflow: 'auto', border: 1, borderColor: 'divider', borderRadius: 1 }}>
                  <Table size="small">
                    <TableBody>
                      {tables[0].rows.slice(0, 6).map((row, rIdx) => (
                        <TableRow key={rIdx}>
                          {row.map((cell, cIdx) => (
                            <TableCell key={cIdx} sx={{ fontSize: '0.72rem', py: 0.5, px: 1 }}>
                              {cell}
                            </TableCell>
                          ))}
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </Box>
                <Stack direction="row" spacing={1}>
                  <Button
                    size="small"
                    variant="contained"
                    startIcon={<DownloadOutlinedIcon />}
                    data-testid="export-tables-csv-btn"
                    component="a"
                    href={getTablesExportUrl(fileId, 'csv')}
                    download
                    fullWidth
                  >
                    CSV
                  </Button>
                  <Button
                    size="small"
                    variant="contained"
                    startIcon={<DownloadOutlinedIcon />}
                    data-testid="export-tables-xlsx-btn"
                    component="a"
                    href={getTablesExportUrl(fileId, 'xlsx')}
                    download
                    fullWidth
                  >
                    Excel (.xlsx)
                  </Button>
                </Stack>
              </>
            )}
          </Stack>
        </AccordionDetails>
      </Accordion>
    </Stack>
  );
}
