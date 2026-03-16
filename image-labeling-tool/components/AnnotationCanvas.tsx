import React, { useState, useRef, useCallback, useLayoutEffect, useEffect, useMemo } from 'react';
import type { ImageAnnotation, BoundingBox, Point } from '../types';
import { TAILWIND_COLORS, hexToRgb } from '../constants';

type Tool = 'pan' | 'annotate' | 'select';

interface AnnotationCanvasProps {
  annotation: ImageAnnotation;
  onUpdateBoxes: (boxes: BoundingBox[]) => void;
  onUpdateBoxLabel: (boxId: number, newLabel: string) => void;
  labels: string[];
  labelColors: { [key: string]: string };
  visibility: 'all' | 'boxes' | 'none';
}

interface PixelBox { x: number; y: number; width: number; height: number; }

// ── Icons ────────────────────────────────────────────────────────────────────
const IconPan = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} className="w-4 h-4">
    <path strokeLinecap="round" strokeLinejoin="round" d="M9 3v10M9 3 6.5 5.5M9 3l2.5 2.5M15 21V11m0 10 2.5-2.5M15 21l-2.5-2.5M3 9h10M3 9l2.5-2.5M3 9l2.5 2.5M21 15H11m10 0-2.5-2.5M21 15l-2.5 2.5" />
  </svg>
);
const IconAnnotate = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} className="w-4 h-4">
    <rect x="3" y="3" width="18" height="18" rx="1" strokeDasharray="4 2" />
    <line x1="12" y1="8" x2="12" y2="16" strokeLinecap="round" />
    <line x1="8" y1="12" x2="16" y2="12" strokeLinecap="round" />
  </svg>
);
const IconSelect = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} className="w-4 h-4">
    <rect x="3" y="3" width="18" height="18" rx="1" strokeDasharray="3 2" />
    <rect x="8" y="8" width="8" height="8" rx="0.5" fill="currentColor" opacity="0.4" />
  </svg>
);
const IconDelete = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} className="w-4 h-4">
    <polyline points="3 6 5 6 21 6" strokeLinecap="round" />
    <path strokeLinecap="round" strokeLinejoin="round" d="M19 6l-1 14H6L5 6" />
    <path strokeLinecap="round" d="M10 11v6M14 11v6M9 6V4h6v2" />
  </svg>
);
const IconUndo = () => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} className="w-4 h-4">
    <path strokeLinecap="round" strokeLinejoin="round" d="M3 10h10a6 6 0 0 1 0 12H9" />
    <polyline strokeLinecap="round" strokeLinejoin="round" points="3 10 7 6 3 10 7 14" />
  </svg>
);

// ── Component ────────────────────────────────────────────────────────────────
const AnnotationCanvas: React.FC<AnnotationCanvasProps> = ({
  annotation, onUpdateBoxes, onUpdateBoxLabel, labels, labelColors, visibility,
}) => {
  const [activeTool, setActiveTool] = useState<Tool>('pan');

  // Multi-selection: set of selected box IDs
  const [selectedIds, setSelectedIds] = useState<Set<number>>(new Set());

  // Marquee selection rect (in canvas-transformed space)
  const [marqueeStart, setMarqueeStart] = useState<Point | null>(null);
  const [marqueeRect, setMarqueeRect] = useState<PixelBox | null>(null);

  const historyRef = useRef<BoundingBox[][]>([]);

  // Annotate draw state
  const [drawStart, setDrawStart] = useState<Point | null>(null);
  const [drawBox, setDrawBox] = useState<PixelBox | null>(null);

  const containerRef = useRef<HTMLDivElement>(null);
  const [canvasDimensions, setCanvasDimensions] = useState({ width: 1, height: 1 });
  const [activeLabel, setActiveLabel] = useState(labels[0] || '');
  const [contextMenu, setContextMenu] = useState<{ x: number; y: number; boxId: number } | null>(null);

  const [isPanning, setIsPanning] = useState(false);
  const lastPanPoint = useRef<Point>({ x: 0, y: 0 });

  // Moving selected boxes
  const [movingSelection, setMovingSelection] = useState<{ startPoint: Point } | null>(null);

  const [hoveredBoxId, setHoveredBoxId] = useState<number | null>(null);
  const [resizingBox, setResizingBox] = useState<{ boxId: number; handle: string } | null>(null);

  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState<Point>({ x: 0, y: 0 });
  const [isZooming, setIsZooming] = useState(false);
  const zoomTimeoutRef = useRef<number | null>(null);

  // ── History ──────────────────────────────────────────────────────────────
  const pushHistory = useCallback(() => {
    historyRef.current = [...historyRef.current, annotation.boxes];
  }, [annotation.boxes]);

  const handleUndo = useCallback(() => {
    if (historyRef.current.length === 0) return;
    const prev = historyRef.current[historyRef.current.length - 1];
    historyRef.current = historyRef.current.slice(0, -1);
    setSelectedIds(new Set());
    onUpdateBoxes(prev);
  }, [onUpdateBoxes]);

  // ── Image geometry ───────────────────────────────────────────────────────
  const imageRenderInfo = useMemo(() => {
    const { width: cw, height: ch } = canvasDimensions;
    const { naturalWidth: iw, naturalHeight: ih } = annotation;
    if (!cw || !ch || !iw || !ih) return { x: 0, y: 0, width: 1, height: 1 };
    const ca = cw / ch, ia = iw / ih;
    if (ia > ca) {
      const rh = cw / ia;
      return { x: 0, y: (ch - rh) / 2, width: cw, height: rh };
    }
    const rw = ch * ia;
    return { x: (cw - rw) / 2, y: 0, width: rw, height: ch };
  }, [canvasDimensions, annotation.naturalWidth, annotation.naturalHeight]);

  // ── Zoom ─────────────────────────────────────────────────────────────────
  const triggerSmoothTransition = useCallback(() => {
    setIsZooming(true);
    if (zoomTimeoutRef.current) clearTimeout(zoomTimeoutRef.current);
    zoomTimeoutRef.current = window.setTimeout(() => setIsZooming(false), 150);
  }, []);

  const resetView = useCallback(() => {
    setScale(1); setOffset({ x: 0, y: 0 }); triggerSmoothTransition();
  }, [triggerSmoothTransition]);

  const zoomAtPoint = useCallback((deltaY: number, screenPoint: Point) => {
    setScale(prev => {
      const newScale = Math.max(0.5, Math.min(deltaY > 0 ? prev / 1.1 : prev * 1.1, 10));
      setOffset(po => {
        const ip = { x: (screenPoint.x - po.x) / prev, y: (screenPoint.y - po.y) / prev };
        return { x: screenPoint.x - ip.x * newScale, y: screenPoint.y - ip.y * newScale };
      });
      triggerSmoothTransition();
      return newScale;
    });
  }, [triggerSmoothTransition]);

  // ── Layout ────────────────────────────────────────────────────────────────
  useLayoutEffect(() => {
    const update = () => {
      if (containerRef.current) {
        const r = containerRef.current.getBoundingClientRect();
        if (r.width > 0 && r.height > 0) setCanvasDimensions({ width: r.width, height: r.height });
      }
    };
    update(); resetView();
    const ro = new ResizeObserver(update);
    if (containerRef.current) ro.observe(containerRef.current);
    return () => ro.disconnect();
  }, [annotation.id, resetView]);

  useEffect(() => {
    if (!labels.includes(activeLabel)) setActiveLabel(labels[0] || '');
  }, [labels, activeLabel]);

  useEffect(() => {
    setSelectedIds(new Set());
    historyRef.current = [];
  }, [annotation.id]);

  // ── Context menu ──────────────────────────────────────────────────────────
  useEffect(() => {
    const close = () => setContextMenu(null);
    if (contextMenu) { setTimeout(() => window.addEventListener('click', close), 0); }
    return () => window.removeEventListener('click', close);
  }, [contextMenu]);

  // ── Coordinate helpers ────────────────────────────────────────────────────
  const toCanvas = useCallback((p: Point): Point => ({
    x: (p.x - offset.x) / scale,
    y: (p.y - offset.y) / scale,
  }), [offset.x, offset.y, scale]);

  const screenOf = (e: React.MouseEvent<Element>): Point | null => {
    if (!containerRef.current) return null;
    const r = containerRef.current.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };

  // ── Marquee helper: find boxes overlapping a canvas-space rect ────────────
  const boxesInMarquee = useCallback((rect: PixelBox): number[] => {
    const sx1 = rect.x, sy1 = rect.y, sx2 = rect.x + rect.width, sy2 = rect.y + rect.height;
    const selNorm = {
      x1: (sx1 - imageRenderInfo.x) / imageRenderInfo.width,
      y1: (sy1 - imageRenderInfo.y) / imageRenderInfo.height,
      x2: (sx2 - imageRenderInfo.x) / imageRenderInfo.width,
      y2: (sy2 - imageRenderInfo.y) / imageRenderInfo.height,
    };
    return annotation.boxes
      .filter(b => !(b.x2 < selNorm.x1 || b.x1 > selNorm.x2 || b.y2 < selNorm.y1 || b.y1 > selNorm.y2))
      .map(b => b.id);
  }, [annotation.boxes, imageRenderInfo]);

  // ── Mouse down ────────────────────────────────────────────────────────────
  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (contextMenu) setContextMenu(null);
    const sp = screenOf(e);
    if (!sp) return;

    // Middle mouse → always pan
    if (e.button === 1) {
      e.preventDefault();
      setIsPanning(true);
      lastPanPoint.current = sp;
      return;
    }
    if (e.button !== 0) return;

    const isOnBox = (e.target as HTMLElement).closest('.box-hit');

    if (activeTool === 'pan') {
      setIsPanning(true);
      lastPanPoint.current = sp;
      return;
    }

    if (activeTool === 'select') {
      if (!isOnBox) {
        // Start rubber-band marquee on empty space
        setSelectedIds(new Set());
        const cp = toCanvas(sp);
        setMarqueeStart(cp);
        setMarqueeRect({ x: cp.x, y: cp.y, width: 0, height: 0 });
      }
      // Clicking on a box is handled by handleBoxMouseDown
      return;
    }

    if (activeTool === 'annotate') {
      if (!isOnBox) {
        const cp = toCanvas(sp);
        const inside =
          cp.x >= imageRenderInfo.x && cp.x <= imageRenderInfo.x + imageRenderInfo.width &&
          cp.y >= imageRenderInfo.y && cp.y <= imageRenderInfo.y + imageRenderInfo.height;
        if (!inside) return;
        setDrawStart(cp);
        setDrawBox({ x: cp.x, y: cp.y, width: 0, height: 0 });
      }
    }
  };

  // ── Mouse move ────────────────────────────────────────────────────────────
  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const sp = screenOf(e);
    if (!sp) return;

    // Resize a single box
    if (resizingBox) {
      const box = annotation.boxes.find(b => b.id === resizingBox.boxId);
      if (!box || !imageRenderInfo.width) return;
      const cp = toCanvas(sp);
      const nx = (cp.x - imageRenderInfo.x) / imageRenderInfo.width;
      const ny = (cp.y - imageRenderInfo.y) / imageRenderInfo.height;
      let { x1, y1, x2, y2 } = box;
      switch (resizingBox.handle) {
        case 'top-left':     x1 = nx; y1 = ny; break;
        case 'top-right':    x2 = nx; y1 = ny; break;
        case 'bottom-left':  x1 = nx; y2 = ny; break;
        case 'bottom-right': x2 = nx; y2 = ny; break;
        case 'top':    y1 = ny; break;
        case 'bottom': y2 = ny; break;
        case 'left':   x1 = nx; break;
        case 'right':  x2 = nx; break;
      }
      if (x1 > x2) [x1, x2] = [x2, x1];
      if (y1 > y2) [y1, y2] = [y2, y1];
      const pw = (x2 - x1) * imageRenderInfo.width;
      const ph = (y2 - y1) * imageRenderInfo.height;
      if (pw < 5 || ph < 5) return;
      onUpdateBoxes(annotation.boxes.map(b => b.id === resizingBox.boxId ? { ...b, x1, y1, x2, y2 } : b));
      return;
    }

    // Move all selected boxes together
    if (movingSelection) {
      const cp = toCanvas(sp);
      const prevCp = toCanvas(movingSelection.startPoint);
      const dx = (cp.x - prevCp.x) / imageRenderInfo.width;
      const dy = (cp.y - prevCp.y) / imageRenderInfo.height;
      onUpdateBoxes(annotation.boxes.map(b =>
        selectedIds.has(b.id)
          ? { ...b, x1: b.x1 + dx, y1: b.y1 + dy, x2: b.x2 + dx, y2: b.y2 + dy }
          : b
      ));
      setMovingSelection({ startPoint: sp });
      return;
    }

    // Pan
    if (isPanning) {
      const dx = sp.x - lastPanPoint.current.x;
      const dy = sp.y - lastPanPoint.current.y;
      setOffset(prev => ({ x: prev.x + dx, y: prev.y + dy }));
      lastPanPoint.current = sp;
      return;
    }

    // Rubber-band marquee
    if (marqueeStart) {
      const cp = toCanvas(sp);
      const w = cp.x - marqueeStart.x, h = cp.y - marqueeStart.y;
      setMarqueeRect({
        x: w >= 0 ? marqueeStart.x : cp.x,
        y: h >= 0 ? marqueeStart.y : cp.y,
        width: Math.abs(w),
        height: Math.abs(h),
      });
      return;
    }

    // Annotate draw
    if (drawStart && activeTool === 'annotate') {
      const cp = toCanvas(sp);
      const w = cp.x - drawStart.x, h = cp.y - drawStart.y;
      setDrawBox({
        x: w >= 0 ? drawStart.x : cp.x,
        y: h >= 0 ? drawStart.y : cp.y,
        width: Math.abs(w),
        height: Math.abs(h),
      });
    }
  };

  // ── Mouse up ──────────────────────────────────────────────────────────────
  const handleMouseUp = (e: React.MouseEvent<HTMLDivElement>) => {
    if (resizingBox) { setResizingBox(null); return; }
    if (movingSelection) { setMovingSelection(null); return; }

    const wasPanning = isPanning;
    setIsPanning(false);
    if (wasPanning) return;

    // Finalize marquee selection
    if (marqueeStart && marqueeRect) {
      if (marqueeRect.width > 4 && marqueeRect.height > 4) {
        const ids = boxesInMarquee(marqueeRect);
        setSelectedIds(new Set(ids));
      }
      setMarqueeStart(null);
      setMarqueeRect(null);
      return;
    }

    // Finalize drawn box
    if (drawStart && drawBox && drawBox.width > 5 && drawBox.height > 5 && activeTool === 'annotate') {
      const { x, y, width, height } = drawBox;
      const newBox: BoundingBox = {
        id: Date.now(),
        label: activeLabel,
        x1: Math.max(0, (x - imageRenderInfo.x) / imageRenderInfo.width),
        y1: Math.max(0, (y - imageRenderInfo.y) / imageRenderInfo.height),
        x2: Math.min(1, (x + width - imageRenderInfo.x) / imageRenderInfo.width),
        y2: Math.min(1, (y + height - imageRenderInfo.y) / imageRenderInfo.height),
      };
      pushHistory();
      onUpdateBoxes([...annotation.boxes, newBox]);
    }
    setDrawStart(null);
    setDrawBox(null);
  };

  // ── Box interaction ───────────────────────────────────────────────────────
  const handleBoxMouseDown = (e: React.MouseEvent, boxId: number) => {
    e.stopPropagation();
    if (e.button !== 0) return;
    const sp = screenOf(e);
    if (!sp) return;

    if (activeTool === 'pan') {
      setIsPanning(true);
      lastPanPoint.current = sp;
      return;
    }

    if (activeTool === 'select') {
      // If not already selected, select just this box
      if (!selectedIds.has(boxId)) {
        setSelectedIds(new Set([boxId]));
      }
      // Start moving the selection
      pushHistory();
      setMovingSelection({ startPoint: sp });
      return;
    }

    if (activeTool === 'annotate') {
      // In annotate mode: can move boxes
      pushHistory();
      setMovingSelection({ startPoint: sp });
      setSelectedIds(new Set([boxId]));
    }
  };

  const handleResizeMouseDown = (e: React.MouseEvent, boxId: number, handle: string) => {
    e.stopPropagation();
    if (activeTool === 'pan') return;
    pushHistory();
    setResizingBox({ boxId, handle });
  };

  const handleDeleteSelected = useCallback(() => {
    if (selectedIds.size === 0) return;
    pushHistory();
    onUpdateBoxes(annotation.boxes.filter(b => !selectedIds.has(b.id)));
    setSelectedIds(new Set());
  }, [selectedIds, annotation.boxes, onUpdateBoxes, pushHistory]);

  // ── Scroll zoom ───────────────────────────────────────────────────────────
  const handleWheel = useCallback((e: WheelEvent) => {
    e.preventDefault();
    if (!containerRef.current) return;
    const r = containerRef.current.getBoundingClientRect();
    zoomAtPoint(e.deltaY, { x: e.clientX - r.left, y: e.clientY - r.top });
  }, [zoomAtPoint]);

  useEffect(() => {
    const el = containerRef.current;
    if (el) el.addEventListener('wheel', handleWheel, { passive: false });
    return () => { el?.removeEventListener('wheel', handleWheel); };
  }, [handleWheel]);

  // ── Context menu ──────────────────────────────────────────────────────────
  const handleContextMenu = (e: React.MouseEvent, boxId: number) => {
    e.preventDefault(); e.stopPropagation();
    if (!containerRef.current) return;
    const r = containerRef.current.getBoundingClientRect();
    setContextMenu({ x: e.clientX - r.left, y: e.clientY - r.top, boxId });
  };

  const handleReassignBox = (newLabel: string) => {
    if (!contextMenu) return;
    onUpdateBoxLabel(contextMenu.boxId, newLabel);
    setContextMenu(null);
  };

  // ── Keyboard shortcuts ────────────────────────────────────────────────────
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (document.activeElement?.tagName.toLowerCase() === 'input') return;
      const key = e.key.toLowerCase();
      if (key === 'h') { setActiveTool('pan'); setSelectedIds(new Set()); return; }
      if (key === 'b') { setActiveTool('annotate'); setSelectedIds(new Set()); return; }
      if (key === 'v') { setActiveTool('select'); return; }
      if ((key === 'delete' || key === 'backspace') && selectedIds.size > 0) {
        e.preventDefault(); handleDeleteSelected(); return;
      }
      if (key === 'z' && (e.ctrlKey || e.metaKey)) {
        e.preventDefault(); handleUndo(); return;
      }
      const n = parseInt(e.key, 10);
      if (!isNaN(n) && n > 0 && n <= labels.length) setActiveLabel(labels[n - 1]);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [labels, selectedIds, handleDeleteSelected, handleUndo]);

  // ── Cursor ────────────────────────────────────────────────────────────────
  let cursorClass =
    activeTool === 'pan' ? 'cursor-grab' :
    activeTool === 'annotate' ? 'cursor-crosshair' :
    'cursor-default';
  if (isPanning || movingSelection) cursorClass = 'cursor-grabbing';
  if (resizingBox) {
    const m: Record<string, string> = {
      'top-left': 'cursor-nwse-resize', 'bottom-right': 'cursor-nwse-resize',
      'top-right': 'cursor-nesw-resize', 'bottom-left': 'cursor-nesw-resize',
      'top': 'cursor-ns-resize', 'bottom': 'cursor-ns-resize',
      'left': 'cursor-ew-resize', 'right': 'cursor-ew-resize',
    };
    cursorClass = m[resizingBox.handle] || 'cursor-grabbing';
  }

  const isTransformed = scale !== 1 || offset.x !== 0 || offset.y !== 0;
  const borderClass = isTransformed
    ? 'border-solid border-cyan-500 shadow-lg shadow-cyan-500/20'
    : 'border-dashed border-gray-700';

  const toolBtn = (tool: Tool, icon: React.ReactNode, title: string) => (
    <button
      title={title}
      onClick={() => { setActiveTool(tool); if (tool !== 'select') setSelectedIds(new Set()); }}
      className={`w-8 h-8 flex items-center justify-center rounded transition-colors ${
        activeTool === tool
          ? 'bg-cyan-600 text-white shadow-md'
          : 'bg-gray-700/80 text-gray-300 hover:bg-gray-600'
      }`}
    >
      {icon}
    </button>
  );

  return (
    <div className="w-full h-full flex flex-col">
      <div
        ref={containerRef}
        className={`relative w-full flex-grow bg-gray-900 border-2 rounded-lg overflow-hidden select-none transition-all duration-200 ${cursorClass} ${borderClass}`}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
        onContextMenu={e => e.preventDefault()}
      >
        {/* Transform layer */}
        <div
          className={`absolute top-0 left-0 ${isZooming ? 'transition-transform duration-100 ease-out' : ''}`}
          style={{
            width: canvasDimensions.width,
            height: canvasDimensions.height,
            transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})`,
            transformOrigin: '0 0',
          }}
        >
          <img
            src={annotation.url}
            alt="Annotation target"
            className="absolute pointer-events-none"
            style={{ left: imageRenderInfo.x, top: imageRenderInfo.y, width: imageRenderInfo.width, height: imageRenderInfo.height }}
            draggable={false}
          />

          <svg className="absolute top-0 left-0 w-full h-full pointer-events-none">
            {/* Annotation boxes */}
            {visibility !== 'none' && annotation.boxes.map(box => {
              const px = imageRenderInfo.x + box.x1 * imageRenderInfo.width;
              const py = imageRenderInfo.y + box.y1 * imageRenderInfo.height;
              const pw = (box.x2 - box.x1) * imageRenderInfo.width;
              const ph = (box.y2 - box.y1) * imageRenderInfo.height;
              const colorHex = TAILWIND_COLORS[labelColors[box.label] || 'red'] || TAILWIND_COLORS['red'];
              const colorRgb = hexToRgb(colorHex);
              const isSelected = selectedIds.has(box.id);
              const isHovered = hoveredBoxId === box.id && activeTool !== 'pan';
              const hs = 8 / scale;

              const handles = [
                { id: 'top-left',     x: px - hs / 2,        y: py - hs / 2,        cursor: 'nwse-resize' },
                { id: 'top-right',    x: px + pw - hs / 2,   y: py - hs / 2,        cursor: 'nesw-resize' },
                { id: 'bottom-left',  x: px - hs / 2,        y: py + ph - hs / 2,   cursor: 'nesw-resize' },
                { id: 'bottom-right', x: px + pw - hs / 2,   y: py + ph - hs / 2,   cursor: 'nwse-resize' },
                { id: 'top',    x: px + pw / 2 - hs / 2,     y: py - hs / 2,        cursor: 'ns-resize' },
                { id: 'bottom', x: px + pw / 2 - hs / 2,     y: py + ph - hs / 2,   cursor: 'ns-resize' },
                { id: 'left',   x: px - hs / 2,              y: py + ph / 2 - hs / 2, cursor: 'ew-resize' },
                { id: 'right',  x: px + pw - hs / 2,         y: py + ph / 2 - hs / 2, cursor: 'ew-resize' },
              ];

              return (
                <g
                  key={box.id}
                  className="box-hit"
                  onMouseEnter={() => setHoveredBoxId(box.id)}
                  onMouseLeave={() => setHoveredBoxId(null)}
                  onMouseDown={ev => handleBoxMouseDown(ev, box.id)}
                  onContextMenu={ev => handleContextMenu(ev, box.id)}
                >
                  <rect
                    x={px} y={py} width={pw} height={ph}
                    stroke={isSelected ? '#fff' : colorHex}
                    strokeWidth={(isSelected ? 2.5 : 2) / scale}
                    strokeDasharray={isSelected ? `${6 / scale}` : undefined}
                    fill={`rgba(${colorRgb}, ${isSelected ? 0.3 : 0.15})`}
                    className="pointer-events-auto"
                    style={{ cursor: activeTool === 'pan' ? 'grab' : activeTool === 'select' ? 'move' : 'grab' }}
                  />
                  {visibility === 'all' && (
                    <text
                      x={px + 4 / scale} y={py + 16 / scale}
                      fill="white" fontSize={14 / scale}
                      className="pointer-events-none font-mono"
                      style={{ textShadow: `0 0 ${4 / scale}px black` }}
                    >
                      {box.label}
                    </text>
                  )}
                  {/* Resize handles: hovered in annotate, selected in select */}
                  {(isHovered || isSelected) && activeTool !== 'pan' && !movingSelection && handles.map(h => (
                    <rect
                      key={h.id} x={h.x} y={h.y} width={hs} height={hs}
                      fill={isSelected ? '#fff' : colorHex}
                      stroke={isSelected ? colorHex : '#fff'}
                      strokeWidth={1 / scale}
                      className="pointer-events-auto"
                      style={{ cursor: h.cursor }}
                      onMouseDown={ev => handleResizeMouseDown(ev, box.id, h.id)}
                    />
                  ))}
                </g>
              );
            })}

            {/* Rubber-band marquee */}
            {marqueeRect && (
              <rect
                x={marqueeRect.x} y={marqueeRect.y}
                width={marqueeRect.width} height={marqueeRect.height}
                stroke="#38bdf8"
                strokeWidth={1.5 / scale}
                fill="rgba(56,189,248,0.1)"
                strokeDasharray={`${5 / scale}`}
              />
            )}

            {/* Draw preview */}
            {drawBox && activeTool === 'annotate' && (
              <rect
                x={drawBox.x} y={drawBox.y}
                width={drawBox.width} height={drawBox.height}
                stroke={TAILWIND_COLORS['lime']}
                strokeWidth={2 / scale}
                fill={`rgba(${hexToRgb(TAILWIND_COLORS['lime'])}, 0.25)`}
                strokeDasharray={`${6 / scale}`}
              />
            )}
          </svg>
        </div>

        {/* Toolbar */}
        <div className="absolute top-2 left-2 flex flex-col gap-1 z-10" onMouseDown={e => e.stopPropagation()}>
          {toolBtn('pan',      <IconPan />,      'Pan (H)')}
          {toolBtn('annotate', <IconAnnotate />, 'Draw BBox (B)')}
          {toolBtn('select',   <IconSelect />,   'Marquee Select (V)')}
          <div className="w-full h-px bg-gray-600 my-0.5" />
          <button
            title={`Delete selected (Del) — ${selectedIds.size} box${selectedIds.size !== 1 ? 'es' : ''}`}
            disabled={selectedIds.size === 0}
            onClick={handleDeleteSelected}
            className="w-8 h-8 flex items-center justify-center rounded transition-colors bg-gray-700/80 text-gray-300 hover:bg-red-600 disabled:opacity-30 disabled:cursor-not-allowed"
          >
            <IconDelete />
          </button>
          <button
            title="Undo (Ctrl+Z)"
            disabled={historyRef.current.length === 0}
            onClick={handleUndo}
            className="w-8 h-8 flex items-center justify-center rounded transition-colors bg-gray-700/80 text-gray-300 hover:bg-gray-600 disabled:opacity-30 disabled:cursor-not-allowed"
          >
            <IconUndo />
          </button>
        </div>

        {/* Zoom controls */}
        <div className="absolute top-2 right-2 flex flex-col gap-1 z-10" onMouseDown={e => e.stopPropagation()}>
          <button onClick={() => zoomAtPoint(-100, { x: canvasDimensions.width / 2, y: canvasDimensions.height / 2 })} className="w-8 h-8 bg-gray-700/80 rounded text-xl hover:bg-cyan-600">+</button>
          <button onClick={() => zoomAtPoint(100,  { x: canvasDimensions.width / 2, y: canvasDimensions.height / 2 })} className="w-8 h-8 bg-gray-700/80 rounded text-xl hover:bg-cyan-600">-</button>
          <button onClick={resetView} className="w-8 h-8 bg-gray-700/80 rounded text-xs font-semibold hover:bg-cyan-600">Fit</button>
        </div>

        {/* Scale */}
        <div className="absolute bottom-2 right-2 bg-black/50 text-white text-xs px-2 py-1 rounded font-mono z-10">
          {(scale * 100).toFixed(0)}%
        </div>

        {/* Active tool */}
        <div className="absolute bottom-2 left-2 bg-black/50 text-xs px-2 py-1 rounded font-mono z-10 text-gray-300">
          {activeTool === 'pan' ? '✋ Pan' : activeTool === 'annotate' ? '⬚ Annotate' : '⬜ Select'}
          {selectedIds.size > 0 && (
            <span className="ml-2 text-cyan-400">· {selectedIds.size} selected</span>
          )}
        </div>

        {/* Context menu */}
        {contextMenu && (
          <div
            style={{ top: contextMenu.y, left: contextMenu.x }}
            className="absolute z-20 bg-gray-800 border border-gray-600 rounded-md shadow-lg p-2 flex flex-col items-start min-w-[150px]"
            onClick={e => e.stopPropagation()}
            onMouseDown={e => e.stopPropagation()}
          >
            <p className="text-xs text-gray-400 px-2 pb-1 border-b border-gray-700 w-full mb-1">Reassign to:</p>
            {labels
              .filter(l => l !== annotation.boxes.find(b => b.id === contextMenu.boxId)?.label)
              .map(label => (
                <button key={label} onClick={() => handleReassignBox(label)} className="w-full text-left text-sm px-2 py-1 rounded hover:bg-cyan-600">
                  {label}
                </button>
              ))}
          </div>
        )}
      </div>

      {/* Info bar */}
      <div className="mt-1 flex justify-between items-center">
        <p className="text-xs text-gray-500">
          <span className="font-semibold text-gray-400">Shortcuts:</span>
          <span className="ml-2">H pan · B draw · V marquee-select</span>
          <span className="mx-1 text-gray-600">|</span>
          <span>Del delete selected</span>
          <span className="mx-1 text-gray-600">|</span>
          <span>Ctrl+Z undo</span>
          <span className="mx-1 text-gray-600">|</span>
          <span>Right-click reassign label</span>
        </p>
        <div className="text-right font-mono text-sm flex-shrink-0 ml-4">
          <p className="font-semibold text-gray-300">{annotation.id}</p>
          <p className="truncate text-xs text-gray-500" title={annotation.url}>{annotation.url}</p>
        </div>
      </div>
    </div>
  );
};

export default AnnotationCanvas;
