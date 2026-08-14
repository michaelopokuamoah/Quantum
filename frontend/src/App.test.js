import React from 'react';
import { render, screen } from '@testing-library/react';

jest.mock('react-leaflet', () => ({
  MapContainer: ({children}) => <div data-testid="map-container">{children}</div>,
  TileLayer: () => <div data-testid="tile-layer" />,
  Marker: ({children}) => <div>{children}</div>,
  Tooltip: ({children}) => <div>{children}</div>,
  useMapEvents: () => ({ setView: jest.fn() }),
}));

jest.mock('leaflet', () => {
  const Default = function Default() {};
  Default.prototype = {_getIconUrl: jest.fn()};
  Default.mergeOptions = jest.fn();
  return {
    __esModule: true,
    default: {
      Icon: {Default},
      divIcon: jest.fn(() => ({})),
    },
  };
});

jest.mock('./firebase', () => ({
  saveCNNTile: jest.fn(),
  getCNNTiles: () => Promise.resolve([]),
  getTileStats: () => Promise.resolve({total:0,mining:0,not_mining:0}),
}));

import App from './App';

test('renders the QGIF application shell and model results tab', () => {
  render(<App />);
  expect(screen.getByText('QGIF')).toBeInTheDocument();
  expect(screen.getByText('Model Results')).toBeInTheDocument();
});
