import React from 'react';

const Header: React.FC = () => {
  return (
    <header className="w-full p-2 flex justify-center items-center bg-gray-800/50 rounded-xl shadow-lg">
      <h1 className="text-2xl font-bold text-cyan-400">
        AI Image Annotation Tool
      </h1>
    </header>
  );
};

export default Header;