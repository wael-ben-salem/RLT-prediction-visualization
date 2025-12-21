import React, { useState } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import {
  Drawer,
  List,
  ListItem,
  ListItemButton,
  ListItemIcon,
  ListItemText,
  Divider,
  Box,
  Typography,
  IconButton,
  Collapse,
  Chip,
  Avatar,
  Tooltip,
} from '@mui/material';
import {
  Dashboard as DashboardIcon,
  CloudUpload as UploadIcon,
  Folder as FolderIcon,
  Settings as SettingsIcon,
  ChevronLeft as ChevronLeftIcon,
  ChevronRight as ChevronRightIcon,
  ExpandLess,
  ExpandMore,
  DataObject as DataIcon,
  ModelTraining as TrainIcon,
  CompareArrows as CompareIcon,
  BarChart as ChartIcon,
  Science as ScienceIcon,
  Storage as StorageIcon,
} from '@mui/icons-material';

const drawerWidth = 280;

const Sidebar = ({ open, onClose, currentSession, onSessionSelect }) => {
  const navigate = useNavigate();
  const location = useLocation();
  const [expandedSection, setExpandedSection] = useState('data');

  const handleSectionClick = (section) => {
    setExpandedSection(expandedSection === section ? null : section);
  };

  const isActive = (path) => {
    if (path === '/') {
      return location.pathname === '/';
    }
    return location.pathname.startsWith(path);
  };

  const menuItems = [
    {
      section: 'data',
      title: 'Data Management',
      icon: <StorageIcon />,
      items: [
        { path: '/upload', label: 'Upload Dataset', icon: <UploadIcon /> },
        { path: '/sessions', label: 'Sessions', icon: <FolderIcon /> },
      ],
    },
    {
      section: 'modeling',
      title: 'Modeling',
      icon: <ScienceIcon />,
      items: [
        ...(currentSession
          ? [
              { path: `/prepare/${currentSession.session_id}`, label: 'Data Preparation', icon: <DataIcon /> },
              { path: `/train/${currentSession.session_id}`, label: 'Model Training', icon: <TrainIcon /> },
              { path: `/compare/${currentSession.session_id}`, label: 'Model Comparison', icon: <CompareIcon /> },
              { path: `/visualize/${currentSession.session_id}`, label: 'Visualizations', icon: <ChartIcon /> },
            ]
          : []),
      ],
    },
  ];

  const quickActions = [
    { label: 'New Dataset', path: '/upload', icon: <UploadIcon /> },
    { label: 'Quick Train', path: currentSession ? `/train/${currentSession.session_id}` : '/upload', icon: <TrainIcon /> },
  ];

  return (
    <Drawer
      variant="persistent"
      anchor="left"
      open={open}
      sx={{
        width: open ? drawerWidth : 0,
        flexShrink: 0,
        '& .MuiDrawer-paper': {
          width: drawerWidth,
          boxSizing: 'border-box',
          borderRight: '1px solid',
          borderColor: 'divider',
          backgroundColor: 'background.paper',
        },
      }}
    >
      {/* Header */}
      <Box
        sx={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          p: 2,
          borderBottom: '1px solid',
          borderColor: 'divider',
          minHeight: 64,
        }}
      >
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
          <Avatar
            sx={{
              bgcolor: 'primary.main',
              width: 32,
              height: 32,
            }}
          >
            <ScienceIcon />
          </Avatar>
          <Box>
            <Typography variant="h6" sx={{ fontWeight: 600, lineHeight: 1 }}>
              RLT Dashboard
            </Typography>
            <Typography variant="caption" color="text.secondary">
              v1.0.0
            </Typography>
          </Box>
        </Box>
        <IconButton onClick={onClose} size="small">
          <ChevronLeftIcon />
        </IconButton>
      </Box>

      {/* Current Session Info */}
      {currentSession && (
        <Box sx={{ p: 2, borderBottom: '1px solid', borderColor: 'divider' }}>
          <Typography variant="subtitle2" color="text.secondary" gutterBottom>
            Current Session
          </Typography>
          <Box
            sx={{
              p: 1.5,
              borderRadius: 1,
              backgroundColor: 'primary.lighter',
              border: '1px solid',
              borderColor: 'primary.light',
            }}
          >
            <Typography variant="body2" fontWeight={500} noWrap>
              {currentSession.dataset_name || 'Unnamed Dataset'}
            </Typography>
            <Box sx={{ display: 'flex', justifyContent: 'space-between', mt: 0.5 }}>
              <Chip
                label={currentSession.problem_type === 'regression' ? 'Regression' : 'Classification'}
                size="small"
                sx={{ height: 20, fontSize: '0.7rem' }}
              />
              <Typography variant="caption" color="text.secondary">
                {currentSession.samples_count?.toLocaleString() || 0} samples
              </Typography>
            </Box>
          </Box>
        </Box>
      )}

      {/* Quick Actions */}
      <Box sx={{ p: 2 }}>
        <Typography variant="subtitle2" color="text.secondary" gutterBottom>
          Quick Actions
        </Typography>
        <Box sx={{ display: 'flex', gap: 1 }}>
          {quickActions.map((action) => (
            <Tooltip key={action.label} title={action.label}>
              <IconButton
                size="small"
                onClick={() => navigate(action.path)}
                sx={{
                  flex: 1,
                  borderRadius: 1,
                  backgroundColor: 'action.hover',
                  '&:hover': {
                    backgroundColor: 'action.selected',
                  },
                }}
              >
                {action.icon}
              </IconButton>
            </Tooltip>
          ))}
        </Box>
      </Box>

      <Divider />

      {/* Navigation Menu */}
      <List sx={{ px: 1, overflowY: 'auto', flexGrow: 1 }}>
        {/* Dashboard */}
        <ListItem disablePadding>
          <ListItemButton
            selected={isActive('/')}
            onClick={() => navigate('/')}
            sx={{
              borderRadius: 1,
              mb: 0.5,
              '&.Mui-selected': {
                backgroundColor: 'primary.lighter',
                color: 'primary.main',
                '&:hover': {
                  backgroundColor: 'primary.lighter',
                },
              },
            }}
          >
            <ListItemIcon sx={{ minWidth: 40, color: 'inherit' }}>
              <DashboardIcon />
            </ListItemIcon>
            <ListItemText primary="Dashboard" />
          </ListItemButton>
        </ListItem>

        {/* Sections */}
        {menuItems.map((section) => (
          <React.Fragment key={section.section}>
            <ListItemButton
              onClick={() => handleSectionClick(section.section)}
              sx={{
                borderRadius: 1,
                mb: 0.5,
              }}
            >
              <ListItemIcon sx={{ minWidth: 40 }}>{section.icon}</ListItemIcon>
              <ListItemText primary={section.title} />
              {expandedSection === section.section ? <ExpandLess /> : <ExpandMore />}
            </ListItemButton>

            <Collapse in={expandedSection === section.section} timeout="auto" unmountOnExit>
              <List component="div" disablePadding>
                {section.items.map((item) => (
                  <ListItem key={item.path} disablePadding>
                    <ListItemButton
                      selected={isActive(item.path)}
                      onClick={() => navigate(item.path)}
                      sx={{
                        borderRadius: 1,
                        mb: 0.5,
                        pl: 4,
                        '&.Mui-selected': {
                          backgroundColor: 'primary.lighter',
                          color: 'primary.main',
                          '&:hover': {
                            backgroundColor: 'primary.lighter',
                          },
                        },
                      }}
                    >
                      <ListItemIcon sx={{ minWidth: 36, color: 'inherit' }}>
                        {item.icon}
                      </ListItemIcon>
                      <ListItemText primary={item.label} />
                    </ListItemButton>
                  </ListItem>
                ))}
              </List>
            </Collapse>
          </React.Fragment>
        ))}
      </List>

      {/* Footer */}
      <Box sx={{ p: 2, borderTop: '1px solid', borderColor: 'divider' }}>
        <Box
          sx={{
            p: 1.5,
            borderRadius: 1,
            backgroundColor: 'background.default',
            textAlign: 'center',
          }}
        >
          <Typography variant="caption" color="text.secondary">
            Need help?{' '}
            <Typography
              component="span"
              variant="caption"
              sx={{ color: 'primary.main', cursor: 'pointer' }}
            >
              View docs
            </Typography>
          </Typography>
        </Box>
      </Box>
    </Drawer>
  );
};

export default Sidebar;