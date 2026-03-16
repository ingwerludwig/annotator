import React, { useState, useEffect } from 'react';

interface DeleteLabelModalProps {
  isOpen: boolean;
  onClose: () => void;
  labelToDelete: string | null;
  otherLabels: string[];
  onConfirm: (label: string, reassignTo?: string) => void;
}

const DeleteLabelModal: React.FC<DeleteLabelModalProps> = ({
  isOpen,
  onClose,
  labelToDelete,
  otherLabels,
  onConfirm,
}) => {
  const [reassignTarget, setReassignTarget] = useState('');

  useEffect(() => {
    if (otherLabels.length > 0) {
      setReassignTarget(otherLabels[0]);
    } else {
      setReassignTarget('');
    }
  }, [otherLabels, isOpen]);

  if (!isOpen || !labelToDelete) return null;

  const handleConfirmDelete = () => {
    onConfirm(labelToDelete);
  };
  
  const handleConfirmReassign = () => {
    if (reassignTarget) {
      onConfirm(labelToDelete, reassignTarget);
    }
  };

  return (
    <div 
      className="fixed inset-0 bg-gray-900/80 backdrop-blur-sm flex items-center justify-center z-50"
      onClick={onClose}
    >
      <div 
        className="bg-gray-800 rounded-xl shadow-lg p-8 w-full max-w-lg border border-gray-700"
        onClick={e => e.stopPropagation()}
      >
        <h2 className="text-2xl font-bold text-red-400 mb-4">Delete Label</h2>
        <p className="text-gray-300 mb-6">
          The label "<span className="font-bold text-white">{labelToDelete}</span>" is currently in use. What would you like to do with the associated bounding boxes?
        </p>

        <div className="space-y-4">
          {/* Reassign Option */}
          <div className={`p-4 rounded-lg border-2 transition-colors ${otherLabels.length > 0 ? 'border-gray-600' : 'border-gray-700 bg-gray-900/50'}`}>
            <h3 className="font-semibold text-lg text-cyan-400">Reassign Boxes</h3>
            <p className="text-sm text-gray-400 mb-3">
              Change the label of all associated boxes to another existing label.
            </p>
            <div className="flex items-center gap-4">
              <select
                value={reassignTarget}
                onChange={e => setReassignTarget(e.target.value)}
                disabled={otherLabels.length === 0}
                className="w-full bg-gray-700 text-white border border-gray-600 rounded-md px-3 py-1.5 focus:ring-2 focus:ring-cyan-500 focus:border-cyan-500 transition duration-200 disabled:opacity-50"
              >
                {otherLabels.map(label => (
                  <option key={label} value={label}>{label}</option>
                ))}
              </select>
              <button
                onClick={handleConfirmReassign}
                disabled={otherLabels.length === 0}
                className="px-6 py-2 bg-cyan-600 text-white font-semibold rounded-lg shadow-md hover:bg-cyan-500 transition duration-300 disabled:bg-gray-600 disabled:cursor-not-allowed"
              >
                Reassign
              </button>
            </div>
             {otherLabels.length === 0 && <p className="text-xs text-yellow-500 mt-2">No other labels available to reassign to.</p>}
          </div>

          {/* Delete Option */}
          <div className="p-4 rounded-lg border-2 border-gray-600">
            <h3 className="font-semibold text-lg text-red-400">Delete Boxes</h3>
            <p className="text-sm text-gray-400 mb-3">
              Permanently remove the label and all bounding boxes associated with it.
            </p>
            <button
              onClick={handleConfirmDelete}
              className="w-full px-6 py-2 bg-red-600 text-white font-semibold rounded-lg shadow-md hover:bg-red-500 transition duration-300"
            >
              Delete Label & Boxes
            </button>
          </div>
        </div>

        <button
          onClick={onClose}
          className="mt-8 w-full text-center text-gray-400 hover:text-white"
        >
          Cancel
        </button>
      </div>
    </div>
  );
};

export default DeleteLabelModal;