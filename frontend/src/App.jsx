import React, { useState, useEffect } from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import { ThemeProvider, createTheme } from '@mui/material/styles';
import CssBaseline from '@mui/material/CssBaseline';
import Container from '@mui/material/Container';
import Box from '@mui/material/Box';
import { SnackbarProvider } from 'notistack';

// Composants
import Navbar from './components/Navbar';
import Sidebar from './components/Sidebar';
import LoadingSpinner from './components/LoadingSpinner';

// Pages
import Dashboard from './pages/Dashboard';
import DataExplorer from './pages/DataExplorer';

import DataUpload from './pages/DataUpload';
import DataPreparation from './pages/DataPreparation';
import ModelTraining from './pages/ModelTraining';
import ModelComparison from './pages/ModelComparison';
import Visualizations from './pages/Visualizations';
import SessionManager from './pages/SessionManager';

// Utils
import { checkBackendHealth } from './utils/api';

// Thème Material-UI
const theme = createTheme({
  palette: {
    mode: 'light',
    primary: {
      main: '#4f46e5',
      light: '#6366f1',
      dark: '#4338ca',
    },
    secondary: {
      main: '#9333ea',
      light: '#a855f7',
      dark: '#7c3aed',
    },
    success: {
      main: '#10b981',
    },
    warning: {
      main: '#f59e0b',
    },
    error: {
      main: '#ef4444',
    },
    background: {
      default: '#f8fafc',
      paper: '#ffffff',
    },
  },
  typography: {
    fontFamily: '"Inter", "Roboto", "Helvetica", "Arial", sans-serif',
    h1: {
      fontWeight: 700,
    },
    h2: {
      fontWeight: 600,
    },
    h3: {
      fontWeight: 600,
    },
    h4: {
      fontWeight: 600,
    },
    h5: {
      fontWeight: 600,
    },
    h6: {
      fontWeight: 600,
    },
  },
  shape: {
    borderRadius: 12,
  },
  components: {
    MuiButton: {
      styleOverrides: {
        root: {
          textTransform: 'none',
          fontWeight: 500,
        },
      },
    },
    MuiCard: {
      styleOverrides: {
        root: {
          borderRadius: 12,
          boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1)',
        },
      },
    },
  },
});

function App() {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [backendStatus, setBackendStatus] = useState('checking');
  const [currentSession, setCurrentSession] = useState(null);

  useEffect(() => {
    // Vérifier la santé du backend au démarrage
    checkBackendHealth()
      .then(() => setBackendStatus('healthy'))
      .catch(() => setBackendStatus('unhealthy'));
  }, []);

  const handleSessionSelect = (session) => {
    setCurrentSession(session);
  };

  if (backendStatus === 'checking') {
    return (
      <ThemeProvider theme={theme}>
        <CssBaseline />
        <Box
          sx={{
            display: 'flex',
            justifyContent: 'center',
            alignItems: 'center',
            height: '100vh',
            backgroundColor: 'background.default',
          }}
        >
          <LoadingSpinner message="Connexion au serveur..." />
        </Box>
      </ThemeProvider>
    );
  }

  if (backendStatus === 'unhealthy') {
    return (
      <ThemeProvider theme={theme}>
        <CssBaseline />
        <Box
          sx={{
            display: 'flex',
            justifyContent: 'center',
            alignItems: 'center',
            height: '100vh',
            backgroundColor: 'background.default',
            p: 4,
          }}
        >
          <Box sx={{ textAlign: 'center', maxWidth: 500 }}>
            <Box sx={{ fontSize: 48, color: 'error.main', mb: 2 }}>⚠️</Box>
            <h1>Serveur non disponible</h1>
            <p style={{ color: 'text.secondary', marginBottom: 24 }}>
              Le serveur backend n'est pas accessible. Veuillez vérifier que :
            </p>
            <ul style={{ textAlign: 'left', marginBottom: 24, color: 'text.secondary' }}>
              <li>Le serveur backend est lancé sur le port 8000</li>
              <li>Vous avez installé toutes les dépendances</li>
              <li>Il n'y a pas de conflit de ports</li>
            </ul>
            <button
              onClick={() => window.location.reload()}
              style={{
                backgroundColor: theme.palette.primary.main,
                color: 'white',
                border: 'none',
                padding: '12px 24px',
                borderRadius: 8,
                cursor: 'pointer',
                fontWeight: 500,
              }}
            >
              Réessayer
            </button>
          </Box>
        </Box>
      </ThemeProvider>
    );
  }

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <SnackbarProvider
        maxSnack={3}
        anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }}
      >
        <Router>
          <Box sx={{ display: 'flex' }}>
            <Sidebar 
              open={sidebarOpen} 
              onClose={() => setSidebarOpen(false)}
              currentSession={currentSession}
              onSessionSelect={handleSessionSelect}
            />
            
            <Box component="main" sx={{ flexGrow: 1, minHeight: '100vh' }}>
              <Navbar 
                onMenuClick={() => setSidebarOpen(!sidebarOpen)} 
                currentSession={currentSession}
              />
              
              <Container maxWidth="xl" sx={{ mt: 3, mb: 4, px: { xs: 2, sm: 3 } }}>
                <Routes>
                  <Route path="/" element={<Dashboard />} />
                  <Route 
                    path="/upload" 
                    element={
                      <DataUpload 
                        onUploadComplete={handleSessionSelect}
                      />
                    } 
                  />
                  <Route 
                    path="/prepare/:sessionId" 
                    element={<DataPreparation />} 
                  />
                  <Route path="/explorer" element={<DataExplorer />} />
<Route path="/explorer/:sessionId" element={<DataExplorer />} />

                  <Route 

                  
                    path="/train/:sessionId" 
                    element={<ModelTraining />} 
                  />
                  <Route 
                    path="/compare/:sessionId" 
                    element={<ModelComparison />} 
                  />
                  <Route 
                    path="/visualize/:sessionId" 
                    element={<Visualizations />} 
                  />
                  <Route 
                    path="/sessions" 
                    element={<SessionManager onSessionSelect={handleSessionSelect} />} 
                  />
                  <Route path="*" element={<Navigate to="/" />} />
                </Routes>
              </Container>
            </Box>
          </Box>
        </Router>
      </SnackbarProvider>
    </ThemeProvider>
  );
}

export default App;