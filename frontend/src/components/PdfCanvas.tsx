import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { PDFDocumentProxy } from 'pdfjs-dist';
import {
  Box,
  Chip,
  IconButton,
  Paper,
  Skeleton,
  Stack,
  Tooltip,
  Typography,
} from '@mui/material';
import ZoomInIcon from '@mui/icons-material/ZoomIn';
import ZoomOutIcon from '@mui/icons-material/ZoomOut';
import FitScreenIcon from '@mui/icons-material/FitScreen';
import WidthNormalIcon from '@mui/icons-material/WidthNormal';
import RotateRightIcon from '@mui/icons-material/RotateRight';
import { useEditorStore } from '../store/useEditorStore';
import type {
  CropBox,
  ImagePlacementDraft,
  NormalizedRect,
  PageMeta,
  PageSearchResult,
  TextBlockItem,
  TextOverlayPreviewDraft,
} from '../types';

function startNormBoxDrag(
  e: React.PointerEvent,
  startBox: NormalizedRect,
  cssWidth: number,
  cssHeight: number,
  onChange: (next: NormalizedRect) => void,
) {
  e.stopPropagation();
  e.preventDefault();
  const startX = e.clientX;
  const startY = e.clientY;
  const onMove = (ev: PointerEvent) => {
    const dx = (ev.clientX - startX) / Math.max(1, cssWidth);
    const dy = (ev.clientY - startY) / Math.max(1, cssHeight);
    onChange({
      ...startBox,
      x: Math.min(1 - startBox.width, Math.max(0, startBox.x + dx)),
      y: Math.min(1 - startBox.height, Math.max(0, startBox.y + dy)),
    });
  };
  const onUp = () => {
    window.removeEventListener('pointermove', onMove);
    window.removeEventListener('pointerup', onUp);
  };
  window.addEventListener('pointermove', onMove);
  window.addEventListener('pointerup', onUp);
}

function startNormBoxResize(
  e: React.PointerEvent,
  startBox: NormalizedRect,
  cssWidth: number,
  cssHeight: number,
  onChange: (next: NormalizedRect) => void,
) {
  e.stopPropagation();
  e.preventDefault();
  const startX = e.clientX;
  const startY = e.clientY;
  const onMove = (ev: PointerEvent) => {
    const dw = (ev.clientX - startX) / Math.max(1, cssWidth);
    const dh = (ev.clientY - startY) / Math.max(1, cssHeight);
    onChange({
      ...startBox,
      width: Math.min(1 - startBox.x, Math.max(0.05, startBox.width + dw)),
      height: Math.min(1 - startBox.y, Math.max(0.03, startBox.height + dh)),
    });
  };
  const onUp = () => {
    window.removeEventListener('pointermove', onMove);
    window.removeEventListener('pointerup', onUp);
  };
  window.addEventListener('pointermove', onMove);
  window.addEventListener('pointerup', onUp);
}

interface PageCanvasProps {
  pdfDoc: PDFDocumentProxy;
  pageNumber: number;
  pageMeta: PageMeta;
  effectiveScale: number;
  viewRotation: number;
  isSelected: boolean;
  matches: PageSearchResult | undefined;
  activeMatchGlobalOffset: number;
  activeMatchGlobalIndex: number;
  cropMode: boolean;
  cropBox: CropBox;
  clickToEditActive: boolean;
  inPlaceEditActive: boolean;
  pageTextBlocks: TextBlockItem[];
  selectedTextBlock: TextBlockItem | null;
  selectedBlockTargetBox: NormalizedRect | null;
  selectedBlockPreview: TextOverlayPreviewDraft | null;
  activeTab: string;
  textboxPlacementMode: boolean;
  textboxBox: NormalizedRect;
  textboxDraft: TextOverlayPreviewDraft | null;
  imageDraft: ImagePlacementDraft | null;
  inkDrawMode: boolean;
  inkStrokes: Array<Array<[number, number]>>;
  onAddInkStroke: (stroke: Array<[number, number]>) => void;
  onCropBoxChange: (box: CropBox) => void;
  onSelectTextBlock: (block: TextBlockItem) => void;
  onInPlaceCommit?: (block: TextBlockItem, newText: string) => Promise<void>;
  onCancelInPlace?: () => void;
  onSelectedBlockTargetBoxChange: (box: NormalizedRect) => void;
  onTextboxBoxChange: (box: NormalizedRect) => void;
  onImageDraftChange: (draft: ImagePlacementDraft) => void;
  onSelectPage: (pageNumber: number) => void;
  registerPageRef: (pageNumber: number, el: HTMLDivElement | null) => void;
}

const PageCanvas = memo(function PageCanvas({
  pdfDoc,
  pageNumber,
  pageMeta,
  effectiveScale,
  viewRotation,
  isSelected,
  matches,
  activeMatchGlobalOffset,
  activeMatchGlobalIndex,
  cropMode,
  cropBox,
  clickToEditActive,
  inPlaceEditActive,
  pageTextBlocks,
  selectedTextBlock,
  selectedBlockTargetBox,
  selectedBlockPreview,
  activeTab,
  textboxPlacementMode,
  textboxBox,
  textboxDraft,
  imageDraft,
  inkDrawMode,
  inkStrokes,
  onAddInkStroke,
  onCropBoxChange,
  onSelectTextBlock,
  onInPlaceCommit,
  onCancelInPlace,
  onSelectedBlockTargetBoxChange,
  onTextboxBoxChange,
  onImageDraftChange,
  onSelectPage,
  registerPageRef,
}: PageCanvasProps) {
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [inView, setInView] = useState(pageNumber <= 2);
  const [sharpLoaded, setSharpLoaded] = useState(false);
  const [inPlaceDraft, setInPlaceDraft] = useState('');
  const [inPlaceBusy, setInPlaceBusy] = useState(false);

  useEffect(() => {
    if (inPlaceEditActive && selectedTextBlock && selectedTextBlock.page === pageNumber) {
      setInPlaceDraft(selectedTextBlock.text);
    }
  }, [inPlaceEditActive, selectedTextBlock, pageNumber]);
  const [activeStroke, setActiveStroke] = useState<Array<[number, number]> | null>(null);

  const totalRotation = (pageMeta.rotation + viewRotation) % 360;
  const swapped = totalRotation === 90 || totalRotation === 270;
  const baseW = swapped ? pageMeta.height : pageMeta.width;
  const baseH = swapped ? pageMeta.width : pageMeta.height;
  const cssWidth = Math.max(120, Math.round(baseW * effectiveScale));
  const cssHeight = Math.max(120, Math.round(baseH * effectiveScale));

  const setRefs = useCallback(
    (el: HTMLDivElement | null) => {
      wrapperRef.current = el;
      registerPageRef(pageNumber, el);
    },
    [pageNumber, registerPageRef],
  );

  useEffect(() => {
    const el = wrapperRef.current;
    if (!el) return;
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          setInView(entry.isIntersecting);
        }
      },
      { rootMargin: '550px 0px' },
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!inView) {
      const c = canvasRef.current;
      if (c && (c.width > 0 || c.height > 0)) {
        c.width = 0;
        c.height = 0;
      }
      setSharpLoaded(false);
      return;
    }
    let cancelled = false;
    let activeTask: { cancel: () => void; promise: Promise<void> } | null = null;
    setSharpLoaded(false);

    const timer = window.setTimeout(async () => {
      try {
        const page = await pdfDoc.getPage(pageNumber);
        if (cancelled) return;

        const canvas = canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        const rot = (page.rotate + viewRotation) % 360;

        // Step 1: fast low-res placeholder render
        const lowScale = Math.max(0.35, effectiveScale * 0.4);
        const lowViewport = page.getViewport({ scale: lowScale, rotation: rot });
        canvas.width = Math.max(1, Math.floor(lowViewport.width));
        canvas.height = Math.max(1, Math.floor(lowViewport.height));
        activeTask = page.render({ canvasContext: ctx, viewport: lowViewport });
        await activeTask.promise;
        if (cancelled) return;

        // Step 2: sharp high-DPI render
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const hiViewport = page.getViewport({ scale: effectiveScale * dpr, rotation: rot });
        canvas.width = Math.max(1, Math.floor(hiViewport.width));
        canvas.height = Math.max(1, Math.floor(hiViewport.height));
        activeTask = page.render({ canvasContext: ctx, viewport: hiViewport });
        await activeTask.promise;
        if (!cancelled) {
          setSharpLoaded(true);
        }
      } catch {
        // Ignore cancelled renders on rapid zoom/scroll
      }
    }, 50);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      try {
        activeTask?.cancel();
      } catch {
        // Ignore cancel errors
      }
    };
  }, [pdfDoc, pageNumber, inView, effectiveScale, viewRotation]);

  const pageMatches = matches?.matches || [];

  return (
    <Box
      ref={setRefs}
      data-testid={`pdf-page-${pageNumber}`}
      data-page-number={pageNumber}
      onClick={() => onSelectPage(pageNumber)}
      sx={{
        position: 'relative',
        width: cssWidth,
        height: cssHeight,
        mx: 'auto',
        my: 2,
        bgcolor: 'background.paper',
        boxShadow: isSelected ? 6 : 2,
        outline: isSelected ? 2 : 0,
        outlineColor: 'primary.main',
        outlineStyle: 'solid',
        borderRadius: 1,
        overflow: 'hidden',
        transition: 'box-shadow 160ms ease, outline-color 160ms ease',
      }}
    >
      {(!inView || !sharpLoaded) && (
        <Skeleton
          variant="rectangular"
          width="100%"
          height="100%"
          sx={{ position: 'absolute', inset: 0, zIndex: 0 }}
        />
      )}

      {inView && (
        <canvas
          ref={canvasRef}
          style={{
            position: 'relative',
            zIndex: 1,
            display: 'block',
            width: '100%',
            height: '100%',
          }}
        />
      )}

      {/* Search match highlights */}
      {pageMatches.length > 0 && (
        <Box
          aria-label={`Search highlights on page ${pageNumber}`}
          sx={{
            position: 'absolute',
            inset: 0,
            zIndex: 2,
            pointerEvents: 'none',
          }}
        >
          {pageMatches.map((rect, idx) => {
            const globalIdx = activeMatchGlobalOffset + idx;
            const isCurrentMatch = globalIdx === activeMatchGlobalIndex;
            return (
              <Box
                key={`${pageNumber}-${idx}`}
                data-testid={isCurrentMatch ? 'active-search-highlight' : 'search-highlight'}
                sx={{
                  position: 'absolute',
                  left: `${rect.x * 100}%`,
                  top: `${rect.y * 100}%`,
                  width: `${rect.width * 100}%`,
                  height: `${rect.height * 100}%`,
                  bgcolor: isCurrentMatch
                    ? 'rgba(249, 115, 22, 0.5)'
                    : 'rgba(250, 204, 21, 0.42)',
                  border: isCurrentMatch ? '2px solid #ea580c' : '1px solid #eab308',
                  borderRadius: 0.5,
                  transition: 'background-color 150ms ease',
                }}
              />
            );
          })}
        </Box>
      )}

      {/* Interactive crop overlay on selected page */}
      {cropMode && isSelected && (
        <Box
          data-testid="crop-overlay"
          sx={{
            position: 'absolute',
            inset: 0,
            zIndex: 3,
            bgcolor: 'rgba(15, 23, 42, 0.25)',
            pointerEvents: 'none',
          }}
        >
          <Box
            sx={{
              position: 'absolute',
              left: `${cropBox.x * 100}%`,
              top: `${cropBox.y * 100}%`,
              width: `${cropBox.width * 100}%`,
              height: `${cropBox.height * 100}%`,
              border: '2px dashed #3b82f6',
              bgcolor: 'rgba(59, 130, 246, 0.08)',
              boxSizing: 'border-box',
              pointerEvents: 'auto',
              cursor: 'crosshair',
            }}
            onClick={(e) => {
              // Quick click-to-nudge center or keep crop box active
              e.stopPropagation();
              onCropBoxChange(cropBox);
            }}
          />
        </Box>
      )}

      {/* Click-to-edit & Direct In-Place text block overlays */}
      {(clickToEditActive || inPlaceEditActive) && pageTextBlocks.length > 0 && (
        <Box
          aria-label={`Clickable text blocks on page ${pageNumber}`}
          sx={{ position: 'absolute', inset: 0, zIndex: 3 }}
        >
          {pageTextBlocks.map((blk) => {
            const isBlockSelected = selectedTextBlock?.block_id === blk.block_id;
            return (
              <Box
                key={blk.block_id}
                data-testid={`canvas-text-block-${blk.block_id}`}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectPage(pageNumber);
                  onSelectTextBlock(blk);
                }}
                sx={{
                  position: 'absolute',
                  left: `${blk.bbox.x * 100}%`,
                  top: `${blk.bbox.y * 100}%`,
                  width: `${blk.bbox.width * 100}%`,
                  height: `${blk.bbox.height * 100}%`,
                  border: isBlockSelected ? '2px solid #2563eb' : '1px dashed rgba(37, 99, 235, 0.7)',
                  bgcolor: isBlockSelected
                    ? 'rgba(37, 99, 235, 0.16)'
                    : 'rgba(37, 99, 235, 0.05)',
                  cursor: 'pointer',
                  borderRadius: 0.5,
                  transition: 'background-color 150ms ease, border-color 150ms ease',
                  '&:hover': {
                    bgcolor: 'rgba(37, 99, 235, 0.14)',
                  },
                }}
              />
            );
          })}
        </Box>
      )}

      {/* Direct In-Place Inline Textarea Overlay */}
      {inPlaceEditActive &&
        selectedTextBlock &&
        selectedTextBlock.page === pageNumber && (
          <Box
            data-testid="in-place-inline-editor"
            onClick={(e) => e.stopPropagation()}
            sx={{
              position: 'absolute',
              left: `${selectedTextBlock.bbox.x * 100}%`,
              top: `${selectedTextBlock.bbox.y * 100}%`,
              minWidth: `${Math.max(12, selectedTextBlock.bbox.width * 100)}%`,
              minHeight: `${Math.max(3.5, selectedTextBlock.bbox.height * 100)}%`,
              zIndex: 6,
            }}
          >
            <Box
              component="textarea"
              autoFocus
              disabled={inPlaceBusy}
              value={inPlaceDraft}
              data-testid="in-place-textarea"
              onChange={(e) => setInPlaceDraft(e.target.value)}
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && onInPlaceCommit) {
                  e.preventDefault();
                  setInPlaceBusy(true);
                  void onInPlaceCommit(selectedTextBlock, inPlaceDraft).finally(() => setInPlaceBusy(false));
                } else if (e.key === 'Escape') {
                  e.preventDefault();
                  onCancelInPlace?.();
                }
              }}
              sx={{
                width: '100%',
                minHeight: '100%',
                p: 0.5,
                m: 0,
                resize: 'both',
                border: '2px solid #2563eb',
                borderRadius: 0.75,
                bgcolor: 'rgba(255, 255, 255, 0.96)',
                color: selectedTextBlock.color || '#111827',
                fontSize: `${Math.max(10, (selectedTextBlock.size || 12) * effectiveScale)}px`,
                lineHeight: 1.25,
                fontFamily: 'inherit',
                outline: 'none',
                boxShadow: '0 4px 16px rgba(15, 23, 42, 0.2)',
              }}
            />
            <Box sx={{ display: 'flex', gap: 0.5, mt: 0.5 }}>
              <Box
                component="button"
                type="button"
                disabled={inPlaceBusy}
                data-testid="in-place-save-btn"
                onClick={() => {
                  if (!onInPlaceCommit) return;
                  setInPlaceBusy(true);
                  void onInPlaceCommit(selectedTextBlock, inPlaceDraft).finally(() => setInPlaceBusy(false));
                }}
                sx={{
                  px: 1,
                  py: 0.35,
                  borderRadius: 1,
                  border: 'none',
                  bgcolor: '#2563eb',
                  color: '#fff',
                  fontSize: '0.72rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                }}
              >
                Save (Ctrl+Enter)
              </Box>
              <Box
                component="button"
                type="button"
                disabled={inPlaceBusy}
                data-testid="in-place-cancel-btn"
                onClick={() => onCancelInPlace?.()}
                sx={{
                  px: 1,
                  py: 0.35,
                  borderRadius: 1,
                  border: '1px solid #cbd5e1',
                  bgcolor: '#fff',
                  color: '#334155',
                  fontSize: '0.72rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                }}
              >
                Cancel (Esc)
              </Box>
            </Box>
          </Box>
        )}

      {/* Draggable & resizable selected Click-to-Edit block overlay */}
      {clickToEditActive &&
        selectedTextBlock &&
        selectedTextBlock.page === pageNumber &&
        selectedBlockTargetBox && (
          <>
            {(Math.abs(selectedBlockTargetBox.x - selectedTextBlock.bbox.x) > 0.002 ||
              Math.abs(selectedBlockTargetBox.y - selectedTextBlock.bbox.y) > 0.002) && (
              <Box
                sx={{
                  position: 'absolute',
                  left: `${selectedTextBlock.bbox.x * 100}%`,
                  top: `${selectedTextBlock.bbox.y * 100}%`,
                  width: `${selectedTextBlock.bbox.width * 100}%`,
                  height: `${selectedTextBlock.bbox.height * 100}%`,
                  bgcolor: 'rgba(255, 255, 255, 0.85)',
                  border: '1px dashed #94a3b8',
                  zIndex: 3,
                  pointerEvents: 'none',
                }}
              />
            )}
            <Box
              data-testid="selected-block-drag-overlay"
              onPointerDown={(e) =>
                startNormBoxDrag(
                  e,
                  selectedBlockTargetBox,
                  cssWidth,
                  cssHeight,
                  onSelectedBlockTargetBoxChange,
                )
              }
              sx={{
                position: 'absolute',
                left: `${selectedBlockTargetBox.x * 100}%`,
                top: `${selectedBlockTargetBox.y * 100}%`,
                width: `${selectedBlockTargetBox.width * 100}%`,
                minHeight: `${selectedBlockTargetBox.height * 100}%`,
                border: '2px solid #2563eb',
                bgcolor: 'rgba(255, 255, 255, 0.92)',
                boxShadow: 3,
                zIndex: 4,
                cursor: 'move',
                touchAction: 'none',
                userSelect: 'none',
                px: 0.25,
                overflow: 'visible',
              }}
            >
              <Typography
                component="div"
                sx={{
                  fontFamily: selectedBlockPreview?.fontFamily || "'Noto Sans', sans-serif",
                  fontSize: `${Math.max(8, (selectedBlockPreview?.size || selectedTextBlock.size || 12) * effectiveScale)}px`,
                  color: selectedBlockPreview?.color || selectedTextBlock.color || '#111827',
                  textAlign: (selectedBlockPreview?.align || selectedTextBlock.align || 'left') as
                    | 'left'
                    | 'center'
                    | 'right'
                    | 'justify',
                  direction: selectedBlockPreview?.rtl ? 'rtl' : 'ltr',
                  lineHeight: 1.22,
                  whiteSpace: 'pre-wrap',
                  wordBreak: 'break-word',
                  pointerEvents: 'none',
                }}
              >
                {selectedBlockPreview?.text ?? selectedTextBlock.text}
              </Typography>
              <Box
                data-testid="selected-block-resize-handle"
                onPointerDown={(e) =>
                  startNormBoxResize(
                    e,
                    selectedBlockTargetBox,
                    cssWidth,
                    cssHeight,
                    onSelectedBlockTargetBoxChange,
                  )
                }
                sx={{
                  position: 'absolute',
                  right: -6,
                  bottom: -6,
                  width: 14,
                  height: 14,
                  borderRadius: '50%',
                  bgcolor: '#2563eb',
                  border: '2px solid #ffffff',
                  cursor: 'nwse-resize',
                  touchAction: 'none',
                }}
              />
            </Box>
          </>
        )}

      {/* Real-time draggable & resizable Add Textbox WYSIWYG overlay */}
      {isSelected &&
        activeTab === 'text' &&
        (textboxPlacementMode || Boolean(textboxDraft?.text.trim())) && (
          <Box
            data-testid="textbox-preview-overlay"
            onPointerDown={(e) =>
              startNormBoxDrag(e, textboxBox, cssWidth, cssHeight, onTextboxBoxChange)
            }
            sx={{
              position: 'absolute',
              left: `${textboxBox.x * 100}%`,
              top: `${textboxBox.y * 100}%`,
              width: `${textboxBox.width * 100}%`,
              minHeight: `${textboxBox.height * 100}%`,
              border: '2px dashed #059669',
              bgcolor: 'rgba(255, 255, 255, 0.82)',
              boxShadow: 2,
              zIndex: 4,
              cursor: 'move',
              touchAction: 'none',
              userSelect: 'none',
              p: 0.5,
            }}
          >
            <Typography
              component="div"
              sx={{
                fontFamily: textboxDraft?.fontFamily || "'Noto Sans', sans-serif",
                fontSize: `${Math.max(8, (textboxDraft?.size || 14) * effectiveScale)}px`,
                color: textboxDraft?.color || '#111827',
                textAlign: (textboxDraft?.align || 'left') as 'left' | 'center' | 'right' | 'justify',
                direction: textboxDraft?.rtl ? 'rtl' : 'ltr',
                lineHeight: 1.24,
                whiteSpace: 'pre-wrap',
                wordBreak: 'break-word',
                pointerEvents: 'none',
              }}
            >
              {textboxDraft?.text?.trim() ? textboxDraft.text : 'Drag to position added text'}
            </Typography>
            <Box
              data-testid="textbox-resize-handle"
              onPointerDown={(e) =>
                startNormBoxResize(e, textboxBox, cssWidth, cssHeight, onTextboxBoxChange)
              }
              sx={{
                position: 'absolute',
                right: -6,
                bottom: -6,
                width: 14,
                height: 14,
                borderRadius: '50%',
                bgcolor: '#059669',
                border: '2px solid #ffffff',
                cursor: 'nwse-resize',
                touchAction: 'none',
              }}
            />
          </Box>
        )}

      {/* Draggable & resizable image placement overlay */}
      {imageDraft && imageDraft.page === pageNumber && (
        <Box
          data-testid="image-draft-overlay"
          onPointerDown={(e) =>
            startNormBoxDrag(e, imageDraft.box, cssWidth, cssHeight, (nextBox) =>
              onImageDraftChange({ ...imageDraft, box: nextBox }),
            )
          }
          sx={{
            position: 'absolute',
            left: `${imageDraft.box.x * 100}%`,
            top: `${imageDraft.box.y * 100}%`,
            width: `${imageDraft.box.width * 100}%`,
            height: `${imageDraft.box.height * 100}%`,
            border: '2px solid #2563eb',
            boxShadow: 3,
            zIndex: 4,
            cursor: 'move',
            userSelect: 'none',
          }}
        >
          <img
            src={imageDraft.previewUrl}
            alt="Image draft"
            draggable={false}
            style={{ width: '100%', height: '100%', objectFit: 'fill', display: 'block' }}
          />
          <Box
            data-testid="image-resize-handle"
            onPointerDown={(e) =>
              startNormBoxResize(e, imageDraft.box, cssWidth, cssHeight, (nextBox) =>
                onImageDraftChange({ ...imageDraft, box: nextBox }),
              )
            }
            sx={{
              position: 'absolute',
              right: -6,
              bottom: -6,
              width: 14,
              height: 14,
              borderRadius: '50%',
              bgcolor: '#2563eb',
              border: '2px solid #ffffff',
              cursor: 'nwse-resize',
            }}
          />
        </Box>
      )}

      {/* Freehand Ink drawing overlay */}
      {inkDrawMode && isSelected && (
        <svg
          data-testid="ink-draw-overlay"
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          onPointerDown={(e) => {
            e.stopPropagation();
            const rect = e.currentTarget.getBoundingClientRect();
            const pt: [number, number] = [
              Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
              Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
            ];
            setActiveStroke([pt]);
            e.currentTarget.setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            if (!activeStroke) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const pt: [number, number] = [
              Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
              Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
            ];
            setActiveStroke([...activeStroke, pt]);
          }}
          onPointerUp={() => {
            if (activeStroke && activeStroke.length >= 2) {
              onAddInkStroke(activeStroke);
            }
            setActiveStroke(null);
          }}
          style={{
            position: 'absolute',
            inset: 0,
            width: '100%',
            height: '100%',
            zIndex: 4,
            cursor: 'crosshair',
            touchAction: 'none',
          }}
        >
          {[...inkStrokes, ...(activeStroke ? [activeStroke] : [])].map((stroke, idx) => (
            <polyline
              key={idx}
              fill="none"
              stroke="#2563eb"
              strokeWidth="0.7"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={stroke.map(([x, y]) => `${x * 100},${y * 100}`).join(' ')}
            />
          ))}
        </svg>
      )}

      <Chip
        label={`Page ${pageNumber}`}
        size="small"
        sx={{
          position: 'absolute',
          right: 8,
          bottom: 8,
          zIndex: 4,
          opacity: 0.85,
          pointerEvents: 'none',
          height: 22,
        }}
      />
    </Box>
  );
});

interface PdfCanvasProps {
  pdfDoc: PDFDocumentProxy | null;
  pages: PageMeta[];
  isEncrypted?: boolean;
  searchResults: PageSearchResult[];
  textBlocks: TextBlockItem[];
  pageScrollSignal: { page: number; seq: number } | null;
  onSelectTextBlock: (block: TextBlockItem) => void;
  onInPlaceCommit?: (block: TextBlockItem, newText: string) => Promise<void>;
  onCancelInPlace?: () => void;
}

export function PdfCanvas({
  pdfDoc,
  pages,
  isEncrypted = false,
  searchResults,
  textBlocks,
  pageScrollSignal,
  onSelectTextBlock,
  onInPlaceCommit,
  onCancelInPlace,
}: PdfCanvasProps) {
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const pageRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const [containerSize, setContainerSize] = useState({ width: 800, height: 700 });
  const pinchStartDistRef = useRef<number | null>(null);
  const pinchStartZoomRef = useRef<number>(1);

  const selectedPage = useEditorStore((s) => s.selectedPage);
  const zoom = useEditorStore((s) => s.zoom);
  const zoomMode = useEditorStore((s) => s.zoomMode);
  const viewRotation = useEditorStore((s) => s.viewRotation);
  const activeMatchGlobalIndex = useEditorStore((s) => s.activeMatchGlobalIndex);
  const cropMode = useEditorStore((s) => s.cropMode);
  const cropBox = useEditorStore((s) => s.cropBox);
  const activeTab = useEditorStore((s) => s.activeTab);
  const clickToEditActive = useEditorStore((s) => s.clickToEditActive);
  const inPlaceEditActive = useEditorStore((s) => s.inPlaceEditActive);
  const selectedTextBlock = useEditorStore((s) => s.selectedTextBlock);
  const selectedBlockTargetBox = useEditorStore((s) => s.selectedBlockTargetBox);
  const selectedBlockPreview = useEditorStore((s) => s.selectedBlockPreview);
  const textboxPlacementMode = useEditorStore((s) => s.textboxPlacementMode);
  const textboxBox = useEditorStore((s) => s.textboxBox);
  const textboxDraft = useEditorStore((s) => s.textboxDraft);
  const imageDraft = useEditorStore((s) => s.imageDraft);
  const inkDrawMode = useEditorStore((s) => s.inkDrawMode);
  const inkStrokes = useEditorStore((s) => s.inkStrokes);

  const setSelectedPage = useEditorStore((s) => s.setSelectedPage);
  const setZoom = useEditorStore((s) => s.setZoom);
  const setZoomMode = useEditorStore((s) => s.setZoomMode);
  const rotateView = useEditorStore((s) => s.rotateView);
  const setCropBox = useEditorStore((s) => s.setCropBox);
  const setSelectedBlockTargetBox = useEditorStore((s) => s.setSelectedBlockTargetBox);
  const setTextboxBox = useEditorStore((s) => s.setTextboxBox);
  const setImageDraft = useEditorStore((s) => s.setImageDraft);
  const addInkStroke = useEditorStore((s) => s.addInkStroke);

  const registerPageRef = useCallback((pageNumber: number, el: HTMLDivElement | null) => {
    if (el) pageRefs.current.set(pageNumber, el);
    else pageRefs.current.delete(pageNumber);
  }, []);

  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        setContainerSize({
          width: entry.contentRect.width,
          height: entry.contentRect.height,
        });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const effectiveScale = useMemo(() => {
    const activeMeta = pages[selectedPage - 1] || pages[0];
    if (!activeMeta) return zoom;
    const totalRot = (activeMeta.rotation + viewRotation) % 360;
    const swapped = totalRot === 90 || totalRot === 270;
    const w = swapped ? activeMeta.height : activeMeta.width;
    const h = swapped ? activeMeta.width : activeMeta.height;

    if (zoomMode === 'fit-width') {
      const availW = Math.max(240, containerSize.width - 48);
      return Number(Math.min(3, Math.max(0.35, availW / w)).toFixed(3));
    }
    if (zoomMode === 'fit-page') {
      const availW = Math.max(240, containerSize.width - 48);
      const availH = Math.max(240, containerSize.height - 64);
      return Number(Math.min(3, Math.max(0.35, Math.min(availW / w, availH / h))).toFixed(3));
    }
    return zoom;
  }, [pages, selectedPage, viewRotation, zoomMode, zoom, containerSize]);

  // Scroll to requested page smoothly
  useEffect(() => {
    if (!pageScrollSignal) return;
    const target = pageRefs.current.get(pageScrollSignal.page);
    if (target) {
      target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [pageScrollSignal]);

  // Map page -> search match offset
  const searchLookup = useMemo(() => {
    const map = new Map<number, { result: PageSearchResult; offset: number }>();
    let offset = 0;
    for (const res of searchResults) {
      map.set(res.pageNumber, { result: res, offset });
      offset += res.matches.length;
    }
    return map;
  }, [searchResults]);

  // Pinch-to-zoom on touch screens + Ctrl+wheel trackpad pinch
  const handleTouchStart = (e: React.TouchEvent) => {
    if (e.touches.length === 2) {
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      pinchStartDistRef.current = Math.hypot(dx, dy);
      pinchStartZoomRef.current = effectiveScale;
    }
  };

  const handleTouchMove = (e: React.TouchEvent) => {
    if (e.touches.length === 2 && pinchStartDistRef.current) {
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      const dist = Math.hypot(dx, dy);
      const factor = dist / pinchStartDistRef.current;
      setZoom(pinchStartZoomRef.current * factor);
    }
  };

  const handleTouchEnd = () => {
    pinchStartDistRef.current = null;
  };

  const handleWheel = (e: React.WheelEvent) => {
    if (e.ctrlKey || e.metaKey) {
      e.preventDefault();
      const delta = e.deltaY < 0 ? 0.1 : -0.1;
      setZoom(effectiveScale + delta);
    }
  };

  return (
    <Box
      sx={{
        flex: 1,
        minWidth: 0,
        display: 'flex',
        flexDirection: 'column',
        position: 'relative',
        bgcolor: 'action.hover',
      }}
    >
      {/* Floating / sticky mini viewer bar */}
      <Paper
        elevation={1}
        sx={{
          mx: 'auto',
          mt: 1,
          px: 1.5,
          py: 0.5,
          borderRadius: 999,
          display: 'flex',
          alignItems: 'center',
          gap: 0.5,
          zIndex: 5,
          border: 1,
          borderColor: 'divider',
        }}
      >
        <Tooltip title="Zoom out">
          <IconButton
            size="small"
            aria-label="Zoom out"
            data-testid="zoom-out-btn"
            onClick={() => setZoom(effectiveScale - 0.15)}
          >
            <ZoomOutIcon fontSize="small" />
          </IconButton>
        </Tooltip>

        <Typography
          variant="caption"
          fontWeight={600}
          data-testid="zoom-percent-label"
          sx={{ minWidth: 44, textAlign: 'center' }}
        >
          {Math.round(effectiveScale * 100)}%
        </Typography>

        <Tooltip title="Zoom in">
          <IconButton
            size="small"
            aria-label="Zoom in"
            data-testid="zoom-in-btn"
            onClick={() => setZoom(effectiveScale + 0.15)}
          >
            <ZoomInIcon fontSize="small" />
          </IconButton>
        </Tooltip>

        <Tooltip title="Fit width">
          <IconButton
            size="small"
            aria-label="Fit width"
            data-testid="fit-width-btn"
            color={zoomMode === 'fit-width' ? 'primary' : 'default'}
            onClick={() => setZoomMode('fit-width')}
          >
            <WidthNormalIcon fontSize="small" />
          </IconButton>
        </Tooltip>

        <Tooltip title="Fit page">
          <IconButton
            size="small"
            aria-label="Fit page"
            data-testid="fit-page-btn"
            color={zoomMode === 'fit-page' ? 'primary' : 'default'}
            onClick={() => setZoomMode('fit-page')}
          >
            <FitScreenIcon fontSize="small" />
          </IconButton>
        </Tooltip>

        <Tooltip title="Rotate view 90° clockwise">
          <IconButton
            size="small"
            aria-label="Rotate view"
            data-testid="rotate-view-btn"
            onClick={() => rotateView(90)}
          >
            <RotateRightIcon fontSize="small" />
          </IconButton>
        </Tooltip>
      </Paper>

      <Box
        ref={scrollContainerRef}
        data-testid="pdf-canvas-scroller"
        onTouchStart={handleTouchStart}
        onTouchMove={handleTouchMove}
        onTouchEnd={handleTouchEnd}
        onWheel={handleWheel}
        sx={{
          flex: 1,
          overflowY: 'auto',
          overflowX: 'auto',
          px: { xs: 1, sm: 3 },
          pb: 6,
          touchAction: 'pan-x pan-y',
        }}
      >
        {isEncrypted ? (
          <Paper
            variant="outlined"
            data-testid="encrypted-pdf-notice"
            sx={{ maxWidth: 460, mx: 'auto', my: 6, p: 4, textAlign: 'center' }}
          >
            <Typography variant="h6" fontWeight={700} gutterBottom>
              Password-Protected PDF (AES-256)
            </Typography>
            <Typography variant="body2" color="text.secondary">
              This version is encrypted. You can download it now, undo to the previous version, or
              enter the password in the Security tab to unlock it.
            </Typography>
          </Paper>
        ) : !pdfDoc ? (
          <Stack spacing={2} alignItems="center" sx={{ py: 4 }}>
            <Skeleton variant="rounded" width="80%" height={420} sx={{ maxWidth: 600 }} />
            <Skeleton variant="rounded" width="80%" height={420} sx={{ maxWidth: 600 }} />
          </Stack>
        ) : (
          pages.map((meta) => {
            const found = searchLookup.get(meta.page_number);
            return (
              <PageCanvas
                key={`${pdfDoc.fingerprints[0]}-${meta.page_number}`}
                pdfDoc={pdfDoc}
                pageNumber={meta.page_number}
                pageMeta={meta}
                effectiveScale={effectiveScale}
                viewRotation={viewRotation}
                isSelected={selectedPage === meta.page_number}
                matches={found?.result}
                activeMatchGlobalOffset={found?.offset ?? 0}
                activeMatchGlobalIndex={activeMatchGlobalIndex}
                cropMode={cropMode}
                cropBox={cropBox}
                clickToEditActive={clickToEditActive}
                inPlaceEditActive={inPlaceEditActive}
                pageTextBlocks={textBlocks.filter((b) => b.page === meta.page_number)}
                selectedTextBlock={selectedTextBlock}
                selectedBlockTargetBox={selectedBlockTargetBox}
                selectedBlockPreview={selectedBlockPreview}
                activeTab={activeTab}
                textboxPlacementMode={textboxPlacementMode}
                textboxBox={textboxBox}
                textboxDraft={textboxDraft}
                imageDraft={imageDraft}
                inkDrawMode={inkDrawMode}
                inkStrokes={inkStrokes}
                onAddInkStroke={addInkStroke}
                onCropBoxChange={setCropBox}
                onSelectTextBlock={onSelectTextBlock}
                onInPlaceCommit={onInPlaceCommit}
                onCancelInPlace={onCancelInPlace}
                onSelectedBlockTargetBoxChange={setSelectedBlockTargetBox}
                onTextboxBoxChange={setTextboxBox}
                onImageDraftChange={setImageDraft}
                onSelectPage={setSelectedPage}
                registerPageRef={registerPageRef}
              />
            );
          })
        )}
      </Box>
    </Box>
  );
}
