import React, { useMemo, useRef, useEffect } from 'react';

interface ImageMapProps {
  images: { id: string; annotated: boolean }[];
  batchSize: number;
  currentOffset: number;
  onCellClick: (batchIndex: number, imageIndex: number) => void;
  onClose: () => void;
}

const ImageMap: React.FC<ImageMapProps> = ({ images, batchSize, currentOffset, onCellClick, onClose }) => {
  const currentBatchIndex = Math.floor(currentOffset / batchSize);
  const currentRowRef = useRef<HTMLTableRowElement>(null);

  // Group images into batches (rows)
  const batches = useMemo(() => {
    const result: { id: string; annotated: boolean }[][] = [];
    for (let i = 0; i < images.length; i += batchSize) {
      result.push(images.slice(i, i + batchSize));
    }
    return result;
  }, [images, batchSize]);

  const annotatedCount = useMemo(() => images.filter(i => i.annotated).length, [images]);

  // Scroll current batch into view when map opens
  useEffect(() => {
    currentRowRef.current?.scrollIntoView({ block: 'center', behavior: 'smooth' });
  }, []);

  return (
    <div className="fixed inset-0 bg-black/70 backdrop-blur-sm flex items-center justify-center z-50 p-4" onClick={onClose}>
      <div
        className="bg-gray-900 border border-gray-700 rounded-xl shadow-2xl flex flex-col max-h-[85vh] w-full max-w-3xl"
        onClick={e => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-3 border-b border-gray-700 flex-shrink-0">
          <div>
            <h2 className="text-lg font-bold text-cyan-400">Image Map</h2>
            <p className="text-xs text-gray-400 mt-0.5">
              {images.length} images · {batches.length} batches of {batchSize} · {annotatedCount} annotated ({images.length > 0 ? Math.round(annotatedCount / images.length * 100) : 0}%)
            </p>
          </div>
          <button onClick={onClose} className="p-1.5 rounded-lg hover:bg-gray-700 text-gray-400 hover:text-white transition-colors">
            <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5" viewBox="0 0 20 20" fill="currentColor">
              <path fillRule="evenodd" d="M4.293 4.293a1 1 0 011.414 0L10 8.586l4.293-4.293a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 01-1.414 1.414L10 11.414l-4.293 4.293a1 1 0 01-1.414-1.414L8.586 10 4.293 5.707a1 1 0 010-1.414z" clipRule="evenodd" />
            </svg>
          </button>
        </div>

        {/* Legend */}
        <div className="flex items-center gap-4 px-5 py-2 border-b border-gray-700 flex-shrink-0 text-xs text-gray-400">
          <div className="flex items-center gap-1.5"><span className="w-3 h-3 rounded-sm bg-green-500 inline-block"></span>Annotated</div>
          <div className="flex items-center gap-1.5"><span className="w-3 h-3 rounded-sm bg-red-500 inline-block"></span>Unannotated</div>
          <div className="flex items-center gap-1.5"><span className="w-3 h-3 rounded-sm bg-cyan-500 ring-2 ring-cyan-300 inline-block"></span>Current batch</div>
        </div>

        {/* Grid */}
        <div className="overflow-y-auto flex-1 px-4 py-3">
          {batches.length === 0 ? (
            <p className="text-gray-500 text-center py-8">No images found.</p>
          ) : (
            <table className="w-full border-collapse text-xs">
              <thead className="sticky top-0 bg-gray-900 z-10">
                <tr>
                  <th className="text-left text-gray-500 font-normal pb-2 pr-3 w-16">Batch</th>
                  {Array.from({ length: batchSize }, (_, i) => (
                    <th key={i} className="text-center text-gray-500 font-normal pb-2 px-0.5 w-8">#{i + 1}</th>
                  ))}
                  <th className="text-right text-gray-500 font-normal pb-2 pl-3">Done</th>
                </tr>
              </thead>
              <tbody>
                {batches.map((batch, batchIdx) => {
                  const isCurrentBatch = batchIdx === currentBatchIndex;
                  const doneCount = batch.filter(img => img.annotated).length;
                  return (
                    <tr
                      key={batchIdx}
                      ref={isCurrentBatch ? currentRowRef : undefined}
                      className={`${isCurrentBatch ? 'bg-cyan-950/40' : 'hover:bg-gray-800/40'} transition-colors`}
                    >
                      <td className={`py-1 pr-3 font-mono ${isCurrentBatch ? 'text-cyan-400 font-bold' : 'text-gray-500'}`}>
                        B{batchIdx + 1}
                      </td>
                      {batch.map((img, imgIdx) => (
                        <td key={imgIdx} className="py-1 px-0.5 text-center">
                          <button
                            onClick={() => onCellClick(batchIdx, imgIdx)}
                            title={`${img.id} — ${img.annotated ? 'Annotated' : 'Unannotated'}\nClick to jump here`}
                            className={`w-7 h-7 rounded-sm transition-all hover:scale-110 hover:brightness-125 focus:outline-none focus:ring-2 focus:ring-white/50 ${
                              img.annotated ? 'bg-green-600' : 'bg-red-600'
                            } ${isCurrentBatch ? 'ring-1 ring-cyan-400/60' : ''}`}
                          />
                        </td>
                      ))}
                      {/* Fill empty slots if last batch is smaller */}
                      {Array.from({ length: batchSize - batch.length }, (_, i) => (
                        <td key={`empty-${i}`} className="py-1 px-0.5 text-center">
                          <div className="w-7 h-7 rounded-sm bg-gray-800/40" />
                        </td>
                      ))}
                      <td className="py-1 pl-3 text-right font-mono text-gray-400">
                        {doneCount}/{batch.length}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
};

export default ImageMap;
