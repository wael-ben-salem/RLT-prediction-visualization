import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Box,
  Paper,
  Typography,
  Grid,
  Card,
  CardContent,
  Button,
  IconButton,
  Chip,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  TextField,
  MenuItem,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Tooltip,
  Alert,
  LinearProgress,
  CircularProgress,
} from '@mui/material';
import {
  Folder as FolderIcon,
  Delete as DeleteIcon,
  Edit as EditIcon,
  Visibility as ViewIcon,
  CloudUpload as UploadIcon,
  Add as AddIcon,
  Refresh as RefreshIcon,
  Science as ScienceIcon,
  TableChart as TableIcon,
  BarChart as ChartIcon,
  CheckCircle as CheckCircleIcon,
  HourglassEmpty as HourglassIcon,
  Warning as WarningIcon,
  FilterList as FilterListIcon,
  Sort as SortIcon,
} from '@mui/icons-material';
import { formatDate, formatNumber } from '../utils/formatters';
import { deleteSession, listSessions, getModels } from '../utils/api';
import LoadingSpinner from '../components/LoadingSpinner';
import ConfirmationDialog from '../components/ConfirmationDialog';
import { enqueueSnackbar } from 'notistack';

const SessionManager = ({ onSessionSelect }) => {
  const navigate = useNavigate();
  
  const [sessions, setSessions] = useState([]);
  const [filteredSessions, setFilteredSessions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState('');
  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false);
  const [sessionToDelete, setSessionToDelete] = useState(null);
  
  // Filtres et recherche
  const [searchTerm, setSearchTerm] = useState('');
  const [filterType, setFilterType] = useState('all');
  const [filterStatus, setFilterStatus] = useState('all');
  const [sortBy, setSortBy] = useState('newest');
  const [stats, setStats] = useState({
    totalSessions: 0,
    preparedSessions: 0,
    totalModels: 0,
    totalSamples: 0,
    regressionCount: 0,
    classificationCount: 0,
  });

  useEffect(() => {
    loadSessions();
  }, []);

  useEffect(() => {
    applyFilters();
  }, [sessions, searchTerm, filterType, filterStatus, sortBy]);

  const loadSessions = async () => {
    try {
      if (!refreshing) setLoading(true);
      setError('');
      
      const response = await listSessions();
      const sessionsData = response.sessions || [];
      
      setSessions(sessionsData);
      
      // Calculer les statistiques
      const totalSessions = sessionsData.length;
      const preparedSessions = sessionsData.filter(s => s.is_prepared).length;
      const totalModels = sessionsData.reduce((sum, s) => sum + (s.models_count || 0), 0);
      const totalSamples = sessionsData.reduce((sum, s) => sum + (s.samples_count || 0), 0);
      const regressionCount = sessionsData.filter(s => s.problem_type === 'regression').length;
      const classificationCount = sessionsData.filter(s => s.problem_type === 'classification').length;
      
      setStats({
        totalSessions,
        preparedSessions,
        totalModels,
        totalSamples,
        regressionCount,
        classificationCount,
      });
      
    } catch (err) {
      console.error('Error loading sessions:', err);
      setError(err.message || 'Failed to load sessions');
      enqueueSnackbar('Failed to load sessions', { variant: 'error' });
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  };

  const applyFilters = () => {
    let filtered = [...sessions];
    
    // Filtre par recherche
    if (searchTerm) {
      filtered = filtered.filter(session =>
        (session.dataset_name && session.dataset_name.toLowerCase().includes(searchTerm.toLowerCase())) ||
        (session.session_id && session.session_id.toLowerCase().includes(searchTerm.toLowerCase())) ||
        (session.target && session.target.toLowerCase().includes(searchTerm.toLowerCase()))
      );
    }
    
    // Filtre par type
    if (filterType !== 'all') {
      filtered = filtered.filter(session => 
        session.problem_type === filterType
      );
    }
    
    // Filtre par statut
    if (filterStatus !== 'all') {
      if (filterStatus === 'prepared') {
        filtered = filtered.filter(session => session.is_prepared);
      } else if (filterStatus === 'raw') {
        filtered = filtered.filter(session => !session.is_prepared);
      }
    }
    
    // Tri
    filtered.sort((a, b) => {
      switch (sortBy) {
        case 'newest':
          return new Date(b.created_at) - new Date(a.created_at);
        case 'oldest':
          return new Date(a.created_at) - new Date(b.created_at);
        case 'name':
          return (a.dataset_name || '').localeCompare(b.dataset_name || '');
        case 'models':
          return (b.models_count || 0) - (a.models_count || 0);
        case 'samples':
          return (b.samples_count || 0) - (a.samples_count || 0);
        default:
          return 0;
      }
    });
    
    setFilteredSessions(filtered);
  };

  const handleRefresh = () => {
    setRefreshing(true);
    loadSessions();
  };

  const handleDeleteClick = (session) => {
    setSessionToDelete(session);
    setDeleteDialogOpen(true);
  };

  const handleDeleteConfirm = async () => {
    if (!sessionToDelete) return;

    try {
      await deleteSession(sessionToDelete.session_id);
      
      // Mettre à jour la liste locale
      setSessions(prev => prev.filter(s => s.session_id !== sessionToDelete.session_id));
      
      setDeleteDialogOpen(false);
      setSessionToDelete(null);
      
      enqueueSnackbar(`Session "${sessionToDelete.dataset_name}" deleted successfully`, { variant: 'success' });
      
    } catch (err) {
      console.error('Error deleting session:', err);
      setError(err.message);
      enqueueSnackbar(`Failed to delete session: ${err.message}`, { variant: 'error' });
    }
  };

  const handleSessionClick = (session) => {
    if (onSessionSelect) {
      onSessionSelect(session);
    }
    
    if (session.is_prepared) {
      navigate(`/train/${session.session_id}`);
    } else {
      navigate(`/prepare/${session.session_id}`);
    }
  };

  const handleVisualizeClick = (session, e) => {
    e.stopPropagation();
    if (session.models_count > 0) {
      navigate(`/visualize/${session.session_id}`);
    } else {
      enqueueSnackbar('No trained models available for visualization', { variant: 'warning' });
    }
  };

  if (loading && !refreshing) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '50vh' }}>
        <LoadingSpinner message="Loading sessions..." />
      </Box>
    );
  }

  return (
    <Box>
      {/* Header */}
      <Box sx={{ mb: 4 }}>
        <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', mb: 2 }}>
          <Box>
            <Typography variant="h4" fontWeight={600} gutterBottom>
              Session Manager
            </Typography>
            <Typography variant="body1" color="text.secondary">
              Manage your datasets, training sessions, and models
            </Typography>
          </Box>
          
          <Box sx={{ display: 'flex', gap: 1 }}>
            <Button
              variant="outlined"
              startIcon={refreshing ? <CircularProgress size={20} /> : <RefreshIcon />}
              onClick={handleRefresh}
              disabled={refreshing}
            >
              {refreshing ? 'Refreshing...' : 'Refresh'}
            </Button>
            <Button
              variant="contained"
              startIcon={<UploadIcon />}
              onClick={() => navigate('/upload')}
            >
              New Dataset
            </Button>
          </Box>
        </Box>

        {/* Filtres et recherche */}
        <Grid container spacing={2} sx={{ mb: 3 }}>
          <Grid item xs={12} md={4}>
            <TextField
              fullWidth
              placeholder="Search sessions..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              InputProps={{
                startAdornment: (
                  <FolderIcon sx={{ mr: 1, color: 'text.secondary' }} />
                ),
              }}
            />
          </Grid>
          <Grid item xs={12} md={2}>
            <TextField
              fullWidth
              select
              label="Type"
              value={filterType}
              onChange={(e) => setFilterType(e.target.value)}
              InputProps={{
                startAdornment: <FilterListIcon sx={{ mr: 1, color: 'text.secondary' }} />,
              }}
            >
              <MenuItem value="all">All Types</MenuItem>
              <MenuItem value="regression">Regression</MenuItem>
              <MenuItem value="classification">Classification</MenuItem>
            </TextField>
          </Grid>
          <Grid item xs={12} md={2}>
            <TextField
              fullWidth
              select
              label="Status"
              value={filterStatus}
              onChange={(e) => setFilterStatus(e.target.value)}
            >
              <MenuItem value="all">All Status</MenuItem>
              <MenuItem value="prepared">Prepared</MenuItem>
              <MenuItem value="raw">Raw</MenuItem>
            </TextField>
          </Grid>
          <Grid item xs={12} md={2}>
            <TextField
              fullWidth
              select
              label="Sort by"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value)}
              InputProps={{
                startAdornment: <SortIcon sx={{ mr: 1, color: 'text.secondary' }} />,
              }}
            >
              <MenuItem value="newest">Newest First</MenuItem>
              <MenuItem value="oldest">Oldest First</MenuItem>
              <MenuItem value="name">Name A-Z</MenuItem>
              <MenuItem value="models">Most Models</MenuItem>
              <MenuItem value="samples">Most Samples</MenuItem>
            </TextField>
          </Grid>
        </Grid>
      </Box>

      {/* Stats Cards dynamiques */}
      <Grid container spacing={3} sx={{ mb: 4 }}>
        <Grid item xs={6} sm={4} md={2}>
          <Card>
            <CardContent sx={{ textAlign: 'center', p: 2 }}>
              <Typography variant="h4" fontWeight={600} color="primary">
                {stats.totalSessions}
              </Typography>
              <Typography variant="caption" color="text.secondary">
                Total Sessions
              </Typography>
            </CardContent>
          </Card>
        </Grid>
        <Grid item xs={6} sm={4} md={2}>
          <Card>
            <CardContent sx={{ textAlign: 'center', p: 2 }}>
              <Typography variant="h4" fontWeight={600} color="success.main">
                {stats.preparedSessions}
              </Typography>
              <Typography variant="caption" color="text.secondary">
                Prepared
              </Typography>
            </CardContent>
          </Card>
        </Grid>
        <Grid item xs={6} sm={4} md={2}>
          <Card>
            <CardContent sx={{ textAlign: 'center', p: 2 }}>
              <Typography variant="h4" fontWeight={600} color="secondary">
                {stats.totalModels}
              </Typography>
              <Typography variant="caption" color="text.secondary">
                Models
              </Typography>
            </CardContent>
          </Card>
        </Grid>
        <Grid item xs={6} sm={4} md={2}>
          <Card>
            <CardContent sx={{ textAlign: 'center', p: 2 }}>
              <Typography variant="h4" fontWeight={600} color="info.main">
                {formatNumber(stats.totalSamples)}
              </Typography>
              <Typography variant="caption" color="text.secondary">
                Total Samples
              </Typography>
            </CardContent>
          </Card>
        </Grid>
        <Grid item xs={6} sm={4} md={2}>
          <Card>
            <CardContent sx={{ textAlign: 'center', p: 2 }}>
              <Typography variant="h4" fontWeight={600} color="primary">
                {stats.regressionCount}
              </Typography>
              <Typography variant="caption" color="text.secondary">
                Regression
              </Typography>
            </CardContent>
          </Card>
        </Grid>
        <Grid item xs={6} sm={4} md={2}>
          <Card>
            <CardContent sx={{ textAlign: 'center', p: 2 }}>
              <Typography variant="h4" fontWeight={600} color="secondary">
                {stats.classificationCount}
              </Typography>
              <Typography variant="caption" color="text.secondary">
                Classification
              </Typography>
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* Sessions Table dynamique */}
      <Paper>
        <TableContainer>
          <Table>
            <TableHead>
              <TableRow>
                <TableCell>Dataset</TableCell>
                <TableCell>Type</TableCell>
                <TableCell>Status</TableCell>
                <TableCell>Models</TableCell>
                <TableCell>Features × Samples</TableCell>
                <TableCell>Created</TableCell>
                <TableCell align="right">Actions</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {filteredSessions.length === 0 ? (
                <TableRow>
                  <TableCell colSpan={7} align="center" sx={{ py: 4 }}>
                    {searchTerm || filterType !== 'all' || filterStatus !== 'all' ? (
                      <>
                        <FolderIcon sx={{ fontSize: 48, color: 'text.secondary', mb: 2 }} />
                        <Typography variant="h6" gutterBottom>
                          No matching sessions found
                        </Typography>
                        <Typography variant="body2" color="text.secondary" paragraph>
                          Try adjusting your search or filters
                        </Typography>
                        <Button
                          variant="outlined"
                          onClick={() => {
                            setSearchTerm('');
                            setFilterType('all');
                            setFilterStatus('all');
                          }}
                        >
                          Clear Filters
                        </Button>
                      </>
                    ) : (
                      <>
                        <FolderIcon sx={{ fontSize: 48, color: 'text.secondary', mb: 2 }} />
                        <Typography variant="h6" gutterBottom>
                          No sessions found
                        </Typography>
                        <Typography variant="body2" color="text.secondary" paragraph>
                          Get started by uploading your first dataset
                        </Typography>
                        <Button
                          variant="contained"
                          startIcon={<UploadIcon />}
                          onClick={() => navigate('/upload')}
                        >
                          Upload Dataset
                        </Button>
                      </>
                    )}
                  </TableCell>
                </TableRow>
              ) : (
                filteredSessions.map((session) => (
                  <TableRow
                    key={session.session_id}
                    hover
                    sx={{ cursor: 'pointer' }}
                    onClick={() => handleSessionClick(session)}
                  >
                    <TableCell>
                      <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
                        <FolderIcon color="primary" />
                        <Box>
                          <Typography variant="body2" fontWeight={500}>
                            {session.dataset_name || 'Unnamed Dataset'}
                          </Typography>
                          <Typography variant="caption" color="text.secondary">
                            ID: {session.session_id}
                          </Typography>
                        </Box>
                      </Box>
                    </TableCell>
                    <TableCell>
                      <Chip
                        label={session.problem_type === 'regression' ? 'Regression' : 'Classification'}
                        color={session.problem_type === 'regression' ? 'primary' : 'secondary'}
                        size="small"
                      />
                    </TableCell>
                    <TableCell>
                      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                        <Chip
                          label={session.is_prepared ? 'Prepared' : 'Raw'}
                          color={session.is_prepared ? 'success' : 'default'}
                          variant="outlined"
                          size="small"
                        />
                        {session.target && (
                          <Chip
                            label={`Target: ${session.target}`}
                            size="small"
                            variant="outlined"
                          />
                        )}
                      </Box>
                    </TableCell>
                    <TableCell>
                      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                        <ScienceIcon fontSize="small" color={session.models_count > 0 ? "primary" : "disabled"} />
                        <Typography variant="body2" color={session.models_count > 0 ? "text.primary" : "text.disabled"}>
                          {session.models_count || 0}
                        </Typography>
                      </Box>
                    </TableCell>
                    <TableCell>
                      <Typography variant="body2">
                        {session.features_count || 0} × {formatNumber(session.samples_count || 0)}
                      </Typography>
                    </TableCell>
                    <TableCell>
                      <Typography variant="body2">
                        {formatDate(session.created_at)}
                      </Typography>
                    </TableCell>
                    <TableCell align="right">
                      <Box sx={{ display: 'flex', justifyContent: 'flex-end', gap: 0.5 }}>
                        <Tooltip title={session.is_prepared ? "View & Train" : "Prepare Data"}>
                          <IconButton
                            size="small"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleSessionClick(session);
                            }}
                            color="primary"
                          >
                            <ViewIcon fontSize="small" />
                          </IconButton>
                        </Tooltip>
                        <Tooltip title="Visualize">
                          <IconButton
                            size="small"
                            onClick={(e) => handleVisualizeClick(session, e)}
                            color="info"
                            disabled={!session.models_count || session.models_count === 0}
                          >
                            <ChartIcon fontSize="small" />
                          </IconButton>
                        </Tooltip>
                        <Tooltip title="Delete">
                          <IconButton
                            size="small"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleDeleteClick(session);
                            }}
                            color="error"
                          >
                            <DeleteIcon fontSize="small" />
                          </IconButton>
                        </Tooltip>
                      </Box>
                    </TableCell>
                  </TableRow>
                ))
              )}
            </TableBody>
          </Table>
        </TableContainer>
      </Paper>

      {/* Footer avec compteur */}
      {filteredSessions.length > 0 && (
        <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mt: 2 }}>
          <Typography variant="caption" color="text.secondary">
            Showing {filteredSessions.length} of {sessions.length} sessions
          </Typography>
          {searchTerm && (
            <Typography variant="caption" color="text.secondary">
              Filtered by: "{searchTerm}"
            </Typography>
          )}
        </Box>
      )}

      {/* Delete Confirmation Dialog */}
      <ConfirmationDialog
        open={deleteDialogOpen}
        onClose={() => setDeleteDialogOpen(false)}
        onConfirm={handleDeleteConfirm}
        title="Delete Session"
        message={`Are you sure you want to delete "${sessionToDelete?.dataset_name}"? This will delete all associated models and data.`}
        confirmText="Delete"
        confirmColor="error"
      />

      {error && (
        <Alert 
          severity="error" 
          sx={{ mt: 2 }}
          action={
            <Button color="inherit" size="small" onClick={loadSessions}>
              Retry
            </Button>
          }
        >
          {error}
        </Alert>
      )}
    </Box>
  );
};

export default SessionManager;