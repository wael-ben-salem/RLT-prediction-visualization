import React from 'react';
import {
  Alert,
  AlertTitle,
  Box,
  Button,
  Typography,
} from '@mui/material';
import { Error as ErrorIcon, Refresh as RefreshIcon } from '@mui/icons-material';

const ErrorAlert = ({ 
  error, 
  onRetry, 
  title = 'Error', 
  severity = 'error',
  showRetry = true,
  fullWidth = false,
}) => {
  const errorMessage = error?.message || error?.toString() || 'An unknown error occurred';

  return (
    <Box sx={fullWidth ? { width: '100%' } : {}}>
      <Alert
        severity={severity}
        icon={<ErrorIcon />}
        sx={{
          borderRadius: 2,
          alignItems: 'center',
          '& .MuiAlert-message': {
            width: '100%',
          },
        }}
      >
        <AlertTitle sx={{ mb: 1 }}>{title}</AlertTitle>
        
        <Typography variant="body2" color="inherit" sx={{ mb: showRetry ? 2 : 0 }}>
          {errorMessage}
        </Typography>

        {error?.details && (
          <Box
            sx={{
              mt: 1,
              p: 1,
              backgroundColor: 'rgba(0,0,0,0.05)',
              borderRadius: 1,
              fontSize: '0.875rem',
              fontFamily: 'monospace',
              whiteSpace: 'pre-wrap',
              wordBreak: 'break-all',
              maxHeight: 200,
              overflow: 'auto',
            }}
          >
            {error.details}
          </Box>
        )}

        {showRetry && onRetry && (
          <Box sx={{ mt: 2, display: 'flex', justifyContent: 'flex-end' }}>
            <Button
              variant="outlined"
              size="small"
              startIcon={<RefreshIcon />}
              onClick={onRetry}
              sx={{ textTransform: 'none' }}
            >
              Retry
            </Button>
          </Box>
        )}
      </Alert>
    </Box>
  );
};

export default ErrorAlert;