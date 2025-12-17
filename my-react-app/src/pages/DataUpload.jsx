import React, { useState, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Box,
  Paper,
  Typography,
  Button,
  Grid,
  Card,
  CardContent,
  Alert,
  LinearProgress,
  Chip,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  IconButton,
  Tooltip,
} from '@mui/material';
import {
  CloudUpload as UploadIcon,
  InsertDriveFile as FileIcon,
  CheckCircle as CheckIcon,
  Error as ErrorIcon,
  Info as InfoIcon,
  Delete as DeleteIcon,
  Preview as PreviewIcon,
} from '@mui/icons-material';
import { useDropzone } from 'react-dropzone';
import { uploadDataset } from '../utils/api';
import { formatBytes, formatNumber } from '../utils/formatters';
import LoadingSpinner from '../components/LoadingSpinner';
import { FILE_TYPES } from '../utils/constants';

const DataUpload = ({ onUploadComplete }) => {
  const navigate = useNavigate();
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [stats, setStats] = useState(null);
  const [error, setError] = useState('');
  const [uploadedFiles, setUploadedFiles] = useState([]);

  const onDrop = useCallback((acceptedFiles) => {
    if (acceptedFiles.length > 0) {
      const selectedFile = acceptedFiles[0];
      const fileExt = '.' + selectedFile.name.split('.').pop().toLowerCase();
      
      // Vérifier le type de fichier
      const isValid = Object.values(FILE_TYPES).some(type => 
        type.extensions.includes(fileExt)
      );

      if (!isValid) {
        setError(`Type de fichier non supporté. Utilisez: ${Object.values(FILE_TYPES).map(t => t.name).join(', ')}`);
        return;
      }

      setFile(selectedFile);
      setError('');
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'text/csv': ['.csv'],
      'application/vnd.ms-excel': ['.xls'],
      'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': ['.xlsx'],
      'application/json': ['.json'],
      'application/parquet': ['.parquet'],
    },
    maxFiles: 1,
    multiple: false,
  });

  const handleUpload = async () => {
    if (!file) {
      setError('Please select a file first');
      return;
    }

    setUploading(true);
    setUploadProgress(0);
    setError('');

    try {
      // Simulation de progression
      const progressInterval = setInterval(() => {
        setUploadProgress(prev => {
          if (prev >= 90) {
            clearInterval(progressInterval);
            return prev;
          }
          return prev + 10;
        });
      }, 200);

      const result = await uploadDataset(file);
      
      clearInterval(progressInterval);
      setUploadProgress(100);

      if (result.success) {
        setStats(result.stats);
        
        // Ajouter aux fichiers uploadés
        setUploadedFiles(prev => [
          {
            id: result.session_id,
            name: file.name,
            size: file.size,
            uploadedAt: new Date().toISOString(),
            sessionId: result.session_id,
          },
          ...prev.slice(0, 4) // Garder les 5 derniers
        ]);

        // Notifier le parent
        if (onUploadComplete) {
          onUploadComplete({
            session_id: result.session_id,
            dataset_name: file.name,
            ...result.stats,
          });
        }

        // Naviguer vers la préparation
        setTimeout(() => {
          navigate(`/prepare/${result.session_id}`);
        }, 0);
      } else {
        setError(result.message || 'Upload failed');
      }
    } catch (err) {
      setError(err.message || 'An error occurred during upload');
    } finally {
      setUploading(false);
    }
  };

  const handleRemoveFile = () => {
    setFile(null);
    setStats(null);
    setError('');
  };

  const handleViewSession = (sessionId) => {
    navigate(`/prepare/${sessionId}`);
  };

  return (
    <Box>
      {/* Header */}
      <Box sx={{ mb: 4 }}>
        <Typography variant="h4" fontWeight={600} gutterBottom>
          Upload Dataset
        </Typography>
        <Typography variant="body1" color="text.secondary">
          Upload your dataset in CSV, Excel, JSON, or Parquet format to start training RLT models.
        </Typography>
      </Box>

      <Grid container spacing={3}>
        {/* Upload Zone */}
        <Grid item xs={12} md={6}>
          <Paper sx={{ p: 3, height: '100%' }}>
            <Typography variant="h6" gutterBottom>
              Upload File
            </Typography>

            <Box
              {...getRootProps()}
              sx={{
                border: '2px dashed',
                borderColor: isDragActive ? 'primary.main' : 'divider',
                borderRadius: 2,
                p: 6,
                textAlign: 'center',
                backgroundColor: isDragActive ? 'primary.lighter' : 'background.default',
                cursor: 'pointer',
                transition: 'all 0.2s',
                mb: 3,
                '&:hover': {
                  borderColor: 'primary.main',
                  backgroundColor: 'primary.lighter',
                },
              }}
            >
              <input {...getInputProps()} />
              <UploadIcon sx={{ fontSize: 48, color: 'primary.main', mb: 2 }} />
              <Typography variant="h6" gutterBottom>
                {isDragActive ? 'Drop the file here' : 'Drag & drop your file'}
              </Typography>
              <Typography variant="body2" color="text.secondary" gutterBottom>
                or
              </Typography>
              <Button variant="outlined" sx={{ mt: 1 }}>
                Browse Files
              </Button>
              <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 2 }}>
                Supports: CSV, Excel, JSON, Parquet (Max 100MB)
              </Typography>
            </Box>

            {file && (
              <Card variant="outlined" sx={{ mb: 3 }}>
                <CardContent>
                  <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                    <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
                      <FileIcon color="primary" />
                      <Box>
                        <Typography variant="subtitle1">{file.name}</Typography>
                        <Typography variant="caption" color="text.secondary">
                          {formatBytes(file.size)}
                        </Typography>
                      </Box>
                    </Box>
                    <Tooltip title="Remove file">
                      <IconButton onClick={handleRemoveFile} size="small">
                        <DeleteIcon />
                      </IconButton>
                    </Tooltip>
                  </Box>
                </CardContent>
              </Card>
            )}

            {uploading && (
              <Box sx={{ mb: 3 }}>
                <Typography variant="body2" color="text.secondary" gutterBottom>
                  Uploading... {uploadProgress}%
                </Typography>
                <LinearProgress variant="determinate" value={uploadProgress} />
              </Box>
            )}

            <Button
              variant="contained"
              fullWidth
              size="large"
              onClick={handleUpload}
              disabled={!file || uploading}
              startIcon={uploading ? <LoadingSpinner size={20} /> : <UploadIcon />}
            >
              {uploading ? 'Uploading...' : 'Upload & Analyze'}
            </Button>

            {error && (
              <Alert severity="error" sx={{ mt: 2 }}>
                {error}
              </Alert>
            )}
          </Paper>
        </Grid>

        {/* File Info & Stats */}
        <Grid item xs={12} md={6}>
          <Paper sx={{ p: 3, height: '100%' }}>
            <Typography variant="h6" gutterBottom>
              {stats ? 'Dataset Analysis' : 'File Information'}
            </Typography>

            {stats ? (
              <Box>
                <Alert severity="success" sx={{ mb: 3 }}>
                  <Box sx={{ display: 'flex', alignItems: 'center' }}>
                    <CheckIcon sx={{ mr: 1 }} />
                    File uploaded successfully!
                  </Box>
                </Alert>

                <Grid container spacing={2} sx={{ mb: 3 }}>
                  <Grid item xs={6}>
                    <Card variant="outlined">
                      <CardContent sx={{ textAlign: 'center' }}>
                        <Typography variant="h3" color="primary">
                          {stats.rows.toLocaleString()}
                        </Typography>
                        <Typography variant="body2" color="text.secondary">
                          Rows
                        </Typography>
                      </CardContent>
                    </Card>
                  </Grid>
                  <Grid item xs={6}>
                    <Card variant="outlined">
                      <CardContent sx={{ textAlign: 'center' }}>
                        <Typography variant="h3" color="secondary">
                          {stats.columns}
                        </Typography>
                        <Typography variant="body2" color="text.secondary">
                          Columns
                        </Typography>
                      </CardContent>
                    </Card>
                  </Grid>
                </Grid>

                <Typography variant="subtitle2" gutterBottom>
                  Column Information
                </Typography>
                <TableContainer component={Paper} variant="outlined">
                  <Table size="small">
                    <TableHead>
                      <TableRow>
                        <TableCell>Column</TableCell>
                        <TableCell>Type</TableCell>
                        <TableCell>Missing</TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {stats.columns_list.slice(0, 10).map((col, idx) => (
                        <TableRow key={idx}>
                          <TableCell>
                            <Typography variant="body2">{col}</Typography>
                          </TableCell>
                          <TableCell>
                            <Chip
                              label={stats.dtypes[col]}
                              size="small"
                              color={
                                stats.dtypes[col].includes('int') || stats.dtypes[col].includes('float')
                                  ? 'primary'
                                  : 'secondary'
                              }
                            />
                          </TableCell>
                          <TableCell>
                            {stats.missing_values[col]} ({stats.missing_percentage[col]}%)
                          </TableCell>
                        </TableRow>
                      ))}
                      {stats.columns_list.length > 10 && (
                        <TableRow>
                          <TableCell colSpan={3} align="center">
                            <Typography variant="caption" color="text.secondary">
                              ... and {stats.columns_list.length - 10} more columns
                            </Typography>
                          </TableCell>
                        </TableRow>
                      )}
                    </TableBody>
                  </Table>
                </TableContainer>

                <Button
                  variant="contained"
                  fullWidth
                  sx={{ mt: 3 }}
                  onClick={() => navigate(`/prepare/${stats.session_id}`)}
                >
                  Continue to Data Preparation
                </Button>
              </Box>
            ) : (
              <Box>
                <Alert severity="info" sx={{ mb: 3 }}>
                  <Box sx={{ display: 'flex', alignItems: 'center' }}>
                    <InfoIcon sx={{ mr: 1 }} />
                    Upload a file to see detailed analysis
                  </Box>
                </Alert>

                <Typography variant="subtitle2" gutterBottom sx={{ mb: 2 }}>
                  Supported Formats
                </Typography>
                <Grid container spacing={2} sx={{ mb: 3 }}>
                  {Object.values(FILE_TYPES).map((type) => (
                    <Grid item xs={6} key={type.name}>
                      <Card variant="outlined">
                        <CardContent sx={{ textAlign: 'center' }}>
                          <Typography variant="h4" sx={{ mb: 1 }}>
                            {type.icon}
                          </Typography>
                          <Typography variant="body2">{type.name}</Typography>
                        </CardContent>
                      </Card>
                    </Grid>
                  ))}
                </Grid>

                <Typography variant="subtitle2" gutterBottom>
                  Recent Uploads
                </Typography>
                {uploadedFiles.length > 0 ? (
                  <TableContainer component={Paper} variant="outlined">
                    <Table size="small">
                      <TableBody>
                        {uploadedFiles.map((file) => (
                          <TableRow key={file.id}>
                            <TableCell>
                              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                                <FileIcon fontSize="small" />
                                <Typography variant="body2" noWrap sx={{ maxWidth: 150 }}>
                                  {file.name}
                                </Typography>
                              </Box>
                            </TableCell>
                            <TableCell>
                              <Typography variant="caption" color="text.secondary">
                                {formatBytes(file.size)}
                              </Typography>
                            </TableCell>
                            <TableCell align="right">
                              <Tooltip title="View session">
                                <IconButton
                                  size="small"
                                  onClick={() => handleViewSession(file.sessionId)}
                                >
                                  <PreviewIcon fontSize="small" />
                                </IconButton>
                              </Tooltip>
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </TableContainer>
                ) : (
                  <Typography variant="body2" color="text.secondary" sx={{ textAlign: 'center', py: 4 }}>
                    No recent uploads
                  </Typography>
                )}
              </Box>
            )}
          </Paper>
        </Grid>
      </Grid>
    </Box>
  );
};

export default DataUpload;